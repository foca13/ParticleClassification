"""
SPT Predictor — real-time per-particle classification with a trained CNN-embed model.

Loads a .tif video, an XML track file, and a trained model checkpoint.
As the video plays, crops are accumulated per particle. Once a particle has
been tracked for MIN_FRAMES frames, a prediction is made every PRED_INTERVAL
frames. Each particle is colour-coded by predicted class; unclassified
particles get a neutral grey box.

Usage
-----
    python scripts/spt_predictor.py
"""
import sys
import threading
import time
import tkinter as tk
import xml.etree.ElementTree as ET
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageTk
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import deeplay as dl
import torch.nn as nn
from trajan.custom_models.classifier import VideoGraphClassifier
from trajan.custom_models.cnn import load_single_crop_cnn_from_checkpoint
from trajan.custom_models.magik import MagikMPM, ImageGraphConv
from trajan.graph import PositionGraphFromTrajectories, VelocityGraphFromTrajectories

# Re-use helpers from spt_viewer (load_video, load_tracks, normalise_frame)
from spt_viewer import load_video, load_tracks, normalise_frame, HAND_CURSOR, SPACING

# Prediction thresholds
MIN_FRAMES    = 20   # minimum accumulated frames before first prediction
PRED_INTERVAL = 20   # re-predict every N frames

# Crop extraction
CROP_SIZE          = 20    # pixels (CNN input)
PHYSICAL_CROP_HALF = 0.36  # µm — half of the 0.72 µm crop used during training
CHANNEL            = 0     # which channel to use

# Class colours
CLASS_COLORS = {
    "late_endosome":       (220,  60,  60),
    "golgi":               ( 60, 200,  80),
    "postgolgitoendosome": ( 80, 120, 220),
}
UNLABELED_COLOR = (170, 170, 170)


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class ParticlePredictor:
    """Wraps a trained CNN-embed model for single-particle inference."""

    def __init__(self, cnn_model, gnn_model, graph_builder, node_features,
                 velocity_std, frame_rate, label_order, model_mode="cnn_embed"):
        self.cnn_model     = cnn_model
        self.gnn_model     = gnn_model
        self.graph_builder = graph_builder
        self.node_features = node_features
        self.velocity_std  = velocity_std
        self.frame_rate    = frame_rate
        self.label_order   = label_order
        self.model_mode    = model_mode

    @classmethod
    def load(cls, ckpt_path: str) -> "ParticlePredictor":
        ckpt_path = Path(ckpt_path)
        run_dir   = ckpt_path.parent

        with open(run_dir / "config.yaml") as f:
            cfg = yaml.safe_load(f)

        data_mode     = cfg["data"]["mode"]
        node_features = cfg["graph"]["node_features"]
        frame_rate    = float(cfg["data"]["frame_rate"])
        max_frame_gap = int(cfg["graph"]["max_frame_gap"])
        label_order   = cfg["data"]["label_order"]
        enc_dim       = cfg["model"]["encoder_dimension"]
        n_blocks      = cfg["model"]["num_blocks"]
        n_classes     = cfg["model"]["num_classes"]
        n_graph_feat  = 1 if node_features == "velocity" else 2

        if node_features == "position":
            graph_builder = PositionGraphFromTrajectories(
                float(cfg["graph"]["connectivity_radius"]), max_frame_gap
            )
            velocity_std = 1.0
        else:
            if "max_velocity_diff" not in cfg["graph"]:
                print("WARNING: config missing velocity_std / max_velocity_diff — "
                      "re-train with an updated trainer to save these values. "
                      "Falling back to defaults (predictions may be inaccurate).")
            graph_builder = VelocityGraphFromTrajectories(
                float(cfg["graph"].get("max_velocity_diff", 8.5)), max_frame_gap, frame_rate
            )
            velocity_std = float(cfg["graph"].get("velocity_std", 1.0))

        state = torch.load(str(ckpt_path), map_location="cpu")["state_dict"]

        if data_mode == "cnn_embed":
            cnn_model = load_single_crop_cnn_from_checkpoint(cfg["graph"]["cnn_embed"]["checkpoint"])

            inner = MagikMPM(
                [enc_dim] * n_blocks,
                out_features=n_classes,
                out_activation=torch.nn.Softmax(dim=1),
            )
            inner.head.configure(in_features=enc_dim + n_graph_feat, out_features=n_classes)

            gnn_model = dl.CategoricalClassifier(
                model=inner,
                optimizer=dl.Adam(lr=float(cfg["training"]["lr"]),
                                  weight_decay=float(cfg["training"]["weight_decay"])),
                loss=torch.nn.CrossEntropyLoss(),
                num_classes=n_classes,
            ).build()
            gnn_model.load_state_dict(state)
            gnn_model.eval()

            return cls(cnn_model, gnn_model, graph_builder, node_features,
                       velocity_std, frame_rate, label_order, model_mode="cnn_embed")

        else:  # "video" — end-to-end model (CNN + GNN jointly trained)
            cnn_cfg     = cfg["model"].get("cnn", {})
            inner_model = ImageGraphConv(
                [enc_dim] * n_blocks,
                out_features=n_classes,
                out_activation=nn.Softmax(dim=1),
                cnn_channels=cnn_cfg.get("channels", [8, 16, 32]),
                kernel_size=cnn_cfg.get("kernel_size", 3),
                fusion=cnn_cfg.get("fusion", "add"),
            )
            inner_model.head.configure(in_features=enc_dim + n_graph_feat, out_features=n_classes)
            inner_model = inner_model.create()

            e2e_model = VideoGraphClassifier(
                model=inner_model,
                optimizer=dl.Adam(lr=float(cfg["training"]["lr"]),
                                  weight_decay=float(cfg["training"]["weight_decay"])),
                loss=nn.CrossEntropyLoss(),
                num_classes=n_classes,
            ).build()
            e2e_model.load_state_dict(state)
            e2e_model.eval()

            return cls(None, e2e_model, graph_builder, node_features,
                       velocity_std, frame_rate, label_order, model_mode="e2e")

    # ------------------------------------------------------------------
    # Crop helpers
    # ------------------------------------------------------------------

    def extract_crop(self, video: np.ndarray, frame: int, x: float, y: float,
                     spacing: float) -> torch.Tensor:
        """Return a (1, CROP_SIZE, CROP_SIZE) float32 crop centred on (x, y)."""
        frame_arr = video[frame, :, :, CHANNEL].astype(np.float32)
        H, W = frame_arr.shape
        half_px = PHYSICAL_CROP_HALF / spacing
        cx, cy  = x / spacing, y / spacing

        x0, x1 = int(round(cx - half_px)), int(round(cx + half_px))
        y0, y1 = int(round(cy - half_px)), int(round(cy + half_px))

        pad_l = max(0, -x0);  pad_r = max(0, x1 - W)
        pad_t = max(0, -y0);  pad_b = max(0, y1 - H)
        x0, x1 = max(0, x0), min(W, x1)
        y0, y1 = max(0, y0), min(H, y1)

        patch = frame_arr[y0:y1, x0:x1]
        if any(p > 0 for p in (pad_l, pad_r, pad_t, pad_b)):
            patch = np.pad(patch, ((pad_t, pad_b), (pad_l, pad_r)), mode="edge")

        if patch.size == 0:
            patch = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
        else:
            pil   = Image.fromarray(patch).resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR)
            patch = np.array(pil, dtype=np.float32)

        return torch.tensor(patch).unsqueeze(0)

    @staticmethod
    def _normalize_crops(crops: torch.Tensor) -> torch.Tensor:
        B    = crops.shape[0]
        flat = crops.view(B, -1)
        lo   = flat.quantile(0.02, dim=1).view(B, 1, 1, 1)
        hi   = flat.quantile(0.98, dim=1).view(B, 1, 1, 1)
        return ((crops - lo) / (hi - lo).clamp(min=1e-6)).clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # Graph building
    # ------------------------------------------------------------------

    def _build_velocity_graph(self, frames, xs, ys, cnn_emb: torch.Tensor | None = None) -> Data:
        vels, vel_frames = [], []
        for i in range(1, len(frames)):
            dt = max((frames[i] - frames[i - 1]) / self.frame_rate, 1e-6)
            vels.append([(xs[i] - xs[i-1]) / dt, (ys[i] - ys[i-1]) / dt])
            vel_frames.append(frames[i])

        vel_arr    = np.array(vels,       dtype=np.float32)
        frames_arr = np.array(vel_frames, dtype=np.int64)
        edges, ea  = self.graph_builder.get_connectivity(vel_arr, frames_arr)
        n_e = len(edges)
        ei  = torch.tensor(edges.T, dtype=torch.long)  if n_e > 0 else torch.zeros((2, 0), dtype=torch.long)
        eat = torch.tensor(ea,      dtype=torch.float) if n_e > 0 else torch.zeros((0, 5), dtype=torch.float)

        graph = Data(x=torch.tensor(vel_arr, dtype=torch.float),
                     edge_index=ei, edge_attr=eat,
                     frames=torch.tensor(frames_arr, dtype=torch.float))

        vt     = graph.x
        speeds = torch.norm(vt, dim=1)
        if vt.shape[0] > 1:
            v_norm  = vt / (speeds.unsqueeze(1) + 1e-10)
            persist = (v_norm[:-1] * v_norm[1:]).sum(dim=1).mean()
        else:
            persist = torch.zeros(1).squeeze()
        graph.graph_features = persist.unsqueeze(0).unsqueeze(0)

        if cnn_emb is not None:
            graph.x = torch.cat([graph.x / self.velocity_std, cnn_emb], dim=1)
        else:
            graph.x = graph.x / self.velocity_std
        return graph

    def _build_position_graph(self, frames, xs, ys, cnn_emb: torch.Tensor) -> Data:
        pos_arr    = np.array([[x, y] for x, y in zip(xs, ys)], dtype=np.float32)
        frames_arr = np.array(frames, dtype=np.int64)
        edges, ea  = self.graph_builder.get_connectivity(pos_arr, frames_arr)
        n_e = len(edges)
        ei  = torch.tensor(edges.T, dtype=torch.long)  if n_e > 0 else torch.zeros((2, 0), dtype=torch.long)
        eat = torch.tensor(ea,      dtype=torch.float) if n_e > 0 else torch.zeros((0, 3), dtype=torch.float)

        graph = Data(x=torch.tensor(pos_arr, dtype=torch.float),
                     edge_index=ei, edge_attr=eat,
                     frames=torch.tensor(frames_arr, dtype=torch.float))

        coords   = graph.x
        steps    = torch.diff(coords, dim=0)
        step_sz  = torch.norm(steps, dim=1)
        local_sc = step_sz.mean() + 1e-10
        T        = coords.shape[0]
        centered = coords - coords.mean(dim=0)
        rg       = torch.norm(centered, dim=1).pow(2).mean().sqrt()
        norm_rg  = rg / (torch.sqrt(local_sc ** 2 * T / 2) + 1e-10)
        graph.graph_features = torch.stack([local_sc, norm_rg]).unsqueeze(0)

        step_std = (step_sz.std() if step_sz.numel() > 1 else local_sc - 1e-10) + 1e-10
        pos_norm = graph.x / step_std
        pos_norm = pos_norm - pos_norm.mean(dim=0)
        graph.x  = torch.cat([pos_norm, cnn_emb], dim=1)
        return graph

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_particles(self, particles: dict, video: np.ndarray,
                          spacing: float) -> dict:
        """Predict classes for a batch of particles.

        Parameters
        ----------
        particles : dict
            pid -> list of (frame, x, y)
        """
        graphs, pids, imgs_list = [], [], []
        for pid, dets in particles.items():
            frames = [d[0] for d in dets]
            xs     = [d[1] for d in dets]
            ys     = [d[2] for d in dets]
            N      = len(frames)

            crop_list = [self.extract_crop(video, f, x, y, spacing)
                         for f, x, y in zip(frames, xs, ys)]
            crops = self._normalize_crops(torch.stack(crop_list))

            if self.model_mode == "e2e":
                if self.node_features == "velocity":
                    if N < 2:
                        continue
                    graph = self._build_velocity_graph(frames, xs, ys)
                    imgs_list.append(crops[1:])  # one crop per velocity node
                else:
                    graph = self._build_position_graph(frames, xs, ys, None)
                    imgs_list.append(crops)
            else:  # cnn_embed
                with torch.no_grad():
                    emb = self.cnn_model.embed(crops)
                if self.node_features == "velocity":
                    if N < 2:
                        continue
                    graph = self._build_velocity_graph(frames, xs, ys, emb[1:])
                else:
                    graph = self._build_position_graph(frames, xs, ys, emb)

            graphs.append(graph)
            pids.append(pid)

        if not graphs:
            return {}

        batch = Batch.from_data_list(graphs)
        with torch.no_grad():
            if self.model_mode == "e2e":
                all_imgs = torch.cat(imgs_list, dim=0)
                logits = self.gnn_model(batch, all_imgs)
            else:
                logits = self.gnn_model(batch)

        pred_indices = torch.argmax(logits, dim=1).tolist()
        return {pid: self.label_order[idx] for pid, idx in zip(pids, pred_indices)}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def build_frame_image(
    frame: np.ndarray,
    dets_by_frame: dict,
    particle_label: dict,
    frame_idx: int,
    spacing: float,
    rect_half: int,
    canvas_w: int,
    canvas_h: int,
) -> ImageTk.PhotoImage:
    img_h, img_w, n_channels = frame.shape
    gap     = 4 if n_channels > 1 else 0
    total_w = img_w * n_channels + gap * (n_channels - 1)
    scale   = min(canvas_w / total_w, canvas_h / img_h)
    panel_w = int(img_w * scale)
    panel_h = int(img_h * scale)
    disp_w  = panel_w * n_channels + gap * (n_channels - 1)

    composite = Image.new("RGB", (disp_w, panel_h), (20, 20, 20))
    for c in range(n_channels):
        chan_img = Image.fromarray(normalise_frame(frame[..., c])).convert("RGB")
        chan_img = chan_img.resize((panel_w, panel_h), Image.NEAREST)
        draw    = ImageDraw.Draw(chan_img)
        r       = int(rect_half * scale)
        line_w  = max(1, int(scale))

        for x, y, pid in dets_by_frame.get(frame_idx, []):
            px    = int((x / spacing) * scale)
            py    = int((y / spacing) * scale)
            lbl   = particle_label.get(pid)
            color = CLASS_COLORS.get(lbl, UNLABELED_COLOR) if lbl else UNLABELED_COLOR
            draw.rectangle([px - r, py - r, px + r, py + r], outline=color, width=line_w)

        composite.paste(chan_img, (c * (panel_w + gap), 0))

    padded   = Image.new("RGB", (canvas_w, canvas_h), (20, 20, 20))
    offset_x = (canvas_w - disp_w) // 2
    offset_y = (canvas_h - panel_h) // 2
    padded.paste(composite, (offset_x, offset_y))
    return ImageTk.PhotoImage(padded)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class SPTPredictor(tk.Tk):
    """SPT viewer with real-time CNN-embed particle classification."""

    CANVAS_W = 800
    CANVAS_H = 600

    def __init__(self):
        super().__init__()
        self.title("SPT Predictor")
        self.resizable(False, False)
        self.configure(bg="#141414")

        # Loaded data
        self.video: np.ndarray | None = None
        self.tracks: list = []
        self.spacing: float = SPACING
        self.predictor: ParticlePredictor | None = None
        self._updating_rect: bool = False

        # Detection index: frame -> [(x, y, pid), ...]
        self._dets_by_frame: dict[int, list] = {}
        # Total detection count per particle (from XML)
        self._particle_total: dict[int, int] = {}

        # Prediction state
        self._particle_dets:      dict[int, list]      = {}
        self._particle_label:     dict[int, str | None] = {}
        self._particle_last_pred: dict[int, int]        = {}

        # Playback
        self.frame_idx: int = 0
        self.playing: bool = False
        self._play_thread: threading.Thread | None = None
        self._photo: ImageTk.PhotoImage | None = None

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction  (matches spt_viewer layout and style)
    # ------------------------------------------------------------------

    def _build_ui(self):
        # Top bar — file loading
        top = tk.Frame(self, bg="#1e1e1e", pady=6)
        top.pack(fill="x", padx=0, pady=0)

        self.option_add("*Font", ("Courier", 14))

        self._make_button(top, "Load .tif",  self._load_video).pack(side="left", padx=(10, 4))
        self._make_button(top, "Load XML",   self._load_xml  ).pack(side="left", padx=4)
        self._make_button(top, "Load Model", self._load_model).pack(side="left", padx=4)

        self._file_label = tk.Label(top, text="No files loaded",
                                    bg="#1e1e1e", fg="#e0e0e0",
                                    font=self.option_add)
        self._file_label.pack(side="left", padx=12)

        self._spacing_label = tk.Label(top, text="spacing: —",
                                       bg="#1e1e1e", fg="#888",
                                       font=self.option_add)
        self._spacing_label.pack(side="right", padx=10)

        self._particles_label = tk.Label(top, text="particles: —",
                                         bg="#1e1e1e", fg="#888",
                                         font=self.option_add)
        self._particles_label.pack(side="right", padx=10)

        # Legend + counter strip
        legend = tk.Frame(self, bg="#1a1a1a", pady=3)
        legend.pack(fill="x")

        for lbl, (r, g, b) in CLASS_COLORS.items():
            short = lbl.replace("postgolgitoendosome", "post→endo")
            tk.Label(legend, text=f"■ {short}",
                     bg="#1a1a1a", fg=f"#{r:02x}{g:02x}{b:02x}",
                     font=self.option_add).pack(side="left", padx=(10, 0))

        tk.Label(legend, text="■ unclassified",
                 bg="#1a1a1a", fg="#aaaaaa",
                 font=self.option_add).pack(side="left", padx=(10, 0))

        self._counter_label = tk.Label(legend, text="",
                                       bg="#1a1a1a", fg="#cccccc",
                                       font=self.option_add, anchor="e")
        self._counter_label.pack(side="right", padx=10)

        # Canvas
        self._canvas = tk.Canvas(self, width=self.CANVAS_W, height=self.CANVAS_H,
                                 bg="#141414", highlightthickness=0)
        self._canvas.pack(padx=0, pady=0)

        # Controls bar
        ctrl = tk.Frame(self, bg="#1e1e1e", pady=8)
        ctrl.pack(fill="x")

        tk.Label(ctrl, text="Frame", bg="#1e1e1e", fg="#9F9F9F",
                 font=self.option_add).grid(row=0, column=0, padx=(12, 4))

        self._frame_var    = tk.IntVar(value=0)
        self._frame_slider = ttk.Scale(ctrl, from_=0, to=0, orient="horizontal",
                                       variable=self._frame_var, length=340,
                                       command=self._on_frame_slide)
        self._frame_slider.grid(row=0, column=1, padx=4)

        self._frame_label = tk.Label(ctrl, text="0 / 0", bg="#1e1e1e", fg="#ccc",
                                     font=self.option_add, width=8)
        self._frame_label.grid(row=0, column=2, padx=4)

        self._play_btn = tk.Button(ctrl, text="▶ Play", command=self._toggle_play,
                                   bg="#2d2d2d", fg="#000000", relief="flat",
                                   padx=12, pady=3, cursor="hand2",
                                   activebackground="#3a3a3a", font=self.option_add)
        self._play_btn.grid(row=0, column=3, padx=(16, 4))

        tk.Label(ctrl, text="FPS", bg="#1e1e1e", fg="#9F9F9F",
                 font=self.option_add).grid(row=0, column=4, padx=(12, 2))
        self._fps_var = tk.IntVar(value=10)
        ttk.Spinbox(ctrl, from_=1, to=60, textvariable=self._fps_var,
                    width=4, font=self.option_add).grid(row=0, column=5, padx=4)

        tk.Label(ctrl, text="Rect px", bg="#1e1e1e", fg="#9F9F9F",
                 font=self.option_add).grid(row=0, column=6, padx=(16, 2))
        self._rect_var = tk.IntVar(value=20)
        rect_spin = ttk.Spinbox(ctrl, from_=1, to=500, textvariable=self._rect_var,
                                width=4, font=self.option_add,
                                command=self._on_rect_px_changed)
        rect_spin.grid(row=0, column=7, padx=4)
        rect_spin.bind("<Return>", lambda e: self._on_rect_px_changed())

        tk.Label(ctrl, text="Rect µm", bg="#1e1e1e", fg="#9F9F9F",
                 font=self.option_add).grid(row=0, column=8, padx=(8, 2))
        self._rect_um_var = tk.DoubleVar(value=round(20 * SPACING, 2))
        rect_um_spin = ttk.Spinbox(ctrl, from_=0.01, to=50.0, increment=0.1,
                                   format="%.2f", textvariable=self._rect_um_var,
                                   width=6, font=self.option_add,
                                   command=self._on_rect_um_changed)
        rect_um_spin.grid(row=0, column=9, padx=4)
        rect_um_spin.bind("<Return>", lambda e: self._on_rect_um_changed())

        # Status bar
        self._status = tk.Label(self, text="Load a .tif, XML and model to begin.",
                                bg="#0e0e0e", fg="#555", font=self.option_add,
                                anchor="w", padx=10)
        self._status.pack(fill="x", side="bottom")

        self._style_ttk()

    def _style_ttk(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TScale", background="#1e1e1e", troughcolor="#2d2d2d",
                        slidercolor="#555")
        style.configure("TSpinbox", fieldbackground="#2d2d2d", background="#2d2d2d",
                        foreground="#e0e0e0", arrowcolor="#888",
                        bordercolor="#333", lightcolor="#333")

    def _make_button(self, parent, text, command):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg="#2a2a2a",
            fg="#030303",
            relief="flat",
            padx=16,
            pady=8,
            font=self.option_add,
            cursor=HAND_CURSOR,
            activebackground="#444444",
            activeforeground="#ffffff",
            borderwidth=0,
        )
        btn.bind("<Enter>", lambda e: btn.config(bg="#3a3a3a"))
        btn.bind("<Leave>", lambda e: btn.config(bg="#2a2a2a"))
        return btn

    # ------------------------------------------------------------------
    # File loading
    # ------------------------------------------------------------------

    def _load_video(self):
        path = filedialog.askopenfilename(
            title="Select .tif video",
            filetypes=[("TIFF files", "*.tif *.tiff"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self._set_status(f"Loading {Path(path).name}…")
            self.video, self.spacing = load_video(path)
            n = len(self.video)
            self._frame_slider.configure(to=n - 1)
            self._frame_var.set(0)
            self.frame_idx = 0
            self._spacing_label.config(text=f"spacing: {self.spacing:.4f} µm/px")
            self._rect_um_var.set(round(self._rect_var.get() * self.spacing, 2))
            self.tracks = []
            self._dets_by_frame = {}
            self._reset_prediction_state()
            self._update_file_label(tif=Path(path).name)
            n_channels = self.video.shape[-1]
            ch_str = f", {n_channels} ch" if n_channels > 1 else ""
            self._set_status(
                f"Loaded {Path(path).name} — {n} frames, "
                f"{self.video.shape[1]}×{self.video.shape[2]} px{ch_str}"
            )
            self._refresh_frame()
        except Exception as e:
            messagebox.showerror("Error loading video", str(e))

    def _load_xml(self):
        path = filedialog.askopenfilename(
            title="Select XML track file",
            filetypes=[("XML files", "*.xml"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.tracks = load_tracks(path)
            self._index_tracks()
            self._reset_prediction_state()
            self._particles_label.config(text=f"particles: {len(self.tracks)}")
            self._update_file_label(xml=Path(path).name)
            self._set_status(f"Loaded {Path(path).name} — {len(self.tracks)} tracks")
            self._refresh_frame()
        except Exception as e:
            messagebox.showerror("Error loading XML", str(e))

    def _load_model(self):
        path = filedialog.askopenfilename(
            title="Select model checkpoint (.ckpt)",
            filetypes=[("Checkpoint files", "*.ckpt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self._set_status("Loading model…")
            self.predictor = ParticlePredictor.load(path)
            self._reset_prediction_state()
            self._update_file_label(model=Path(path).parent.name)
            self._set_status(
                f"Model loaded [{self.predictor.model_mode}] — "
                f"{self.predictor.node_features} features — "
                f"classes: {', '.join(self.predictor.label_order)}"
            )
            self._refresh_frame()
        except Exception as e:
            messagebox.showerror("Error loading model", str(e))

    def _index_tracks(self):
        self._dets_by_frame  = {}
        self._particle_total = {}
        for pid, trajectory in enumerate(self.tracks):
            self._particle_total[pid] = len(trajectory)
            for t, x, y in trajectory:
                self._dets_by_frame.setdefault(int(t), []).append((x, y, pid))

    def _reset_prediction_state(self):
        self._particle_dets      = {}
        self._particle_label     = {}
        self._particle_last_pred = {}

    def _update_file_label(self, tif=None, xml=None, model=None):
        parts = getattr(self, "_file_parts", {"tif": "", "xml": "", "model": ""})
        self._file_parts = parts
        if tif   is not None: parts["tif"]   = tif
        if xml   is not None: parts["xml"]   = xml
        if model is not None: parts["model"] = model
        label = " | ".join(f"{k}: {v}" for k, v in parts.items() if v)
        self._file_label.config(text=label or "No files loaded", fg="#aaa")

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _run_predictions(self, frame_idx: int):
        if self.predictor is None or not self.tracks:
            return

        for x, y, pid in self._dets_by_frame.get(frame_idx, []):
            self._particle_dets.setdefault(pid, []).append((frame_idx, x, y))
            if pid not in self._particle_label:
                self._particle_label[pid] = None

        to_predict = {}
        for pid, dets in self._particle_dets.items():
            if self._particle_total.get(pid, 0) < MIN_FRAMES:
                continue
            if len(dets) < MIN_FRAMES:
                continue
            last = self._particle_last_pred.get(pid, -999)
            if last < 0 or (frame_idx - last) >= PRED_INTERVAL:
                to_predict[pid] = dets

        if not to_predict:
            return

        results = self.predictor.predict_particles(to_predict, self.video, self.spacing)
        for pid, lbl in results.items():
            self._particle_label[pid]     = lbl
            self._particle_last_pred[pid] = frame_idx

    # ------------------------------------------------------------------
    # Counter
    # ------------------------------------------------------------------

    def _update_counter(self, frame_idx: int):
        if not self.predictor:
            self._counter_label.config(text="")
            return

        present = {pid for _, _, pid in self._dets_by_frame.get(frame_idx, [])}
        total   = len(present)
        if total == 0:
            self._counter_label.config(text="0 particles")
            return

        counts = {lbl: 0 for lbl in self.predictor.label_order}
        counts["none"] = 0
        for pid in present:
            lbl = self._particle_label.get(pid)
            if lbl in counts:
                counts[lbl] += 1
            else:
                counts["none"] += 1

        parts = [f"{total} total"]
        for lbl in self.predictor.label_order:
            n     = counts[lbl]
            short = lbl.replace("postgolgitoendosome", "post→endo")
            parts.append(f"{short} {n}/{total} ({100*n/total:.0f}%)")
        n_none = counts["none"]
        parts.append(f"none {n_none}/{total} ({100*n_none/total:.0f}%)")
        self._counter_label.config(text="   ".join(parts))

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _refresh_frame(self, *_):
        if self.video is None:
            return
        n = len(self.video)
        self.frame_idx = max(0, min(int(self._frame_var.get()), n - 1))
        self._frame_label.config(text=f"{self.frame_idx} / {n - 1}")

        self._run_predictions(self.frame_idx)
        self._update_counter(self.frame_idx)

        photo = build_frame_image(
            frame=self.video[self.frame_idx],
            dets_by_frame=self._dets_by_frame,
            particle_label=self._particle_label,
            frame_idx=self.frame_idx,
            spacing=self.spacing,
            rect_half=self._rect_var.get(),
            canvas_w=self.CANVAS_W,
            canvas_h=self.CANVAS_H,
        )
        self._photo = photo
        self._canvas.delete("all")
        self._canvas.create_image(0, 0, anchor="nw", image=photo)

    def _on_rect_px_changed(self, *_):
        if self._updating_rect:
            return
        self._updating_rect = True
        try:
            px = max(1, int(self._rect_var.get()))
            self._rect_var.set(px)
            self._rect_um_var.set(round(px * self.spacing, 2))
        except (tk.TclError, ValueError):
            pass
        finally:
            self._updating_rect = False
        self._refresh_frame()

    def _on_rect_um_changed(self, *_):
        if self._updating_rect:
            return
        self._updating_rect = True
        try:
            um = float(self._rect_um_var.get())
            px = max(1, round(um / self.spacing))
            self._rect_var.set(px)
            self._rect_um_var.set(round(um, 2))
        except (tk.TclError, ValueError, ZeroDivisionError):
            pass
        finally:
            self._updating_rect = False
        self._refresh_frame()

    def _on_frame_slide(self, val):
        new_idx = int(float(val))
        if new_idx < self.frame_idx:
            self._reset_prediction_state()
        self._refresh_frame()

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------

    def _toggle_play(self):
        if self.playing:
            self.playing = False
            self._play_btn.config(text="▶ Play")
        else:
            self.playing = True
            self._play_btn.config(text="⏸ Pause")
            self._play_thread = threading.Thread(target=self._play_loop, daemon=True)
            self._play_thread.start()

    def _play_loop(self):
        while self.playing:
            if self.video is None:
                break
            next_frame = (self.frame_idx + 1) % len(self.video)
            self._frame_var.set(next_frame)
            self.after(0, self._refresh_frame)
            fps = max(1, self._fps_var.get())
            time.sleep(1.0 / fps)
        self.playing = False
        self.after(0, lambda: self._play_btn.config(text="▶ Play"))

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def _set_status(self, msg: str):
        self._status.config(text=msg)
        self.update_idletasks()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _filter_macos_button_warnings():
    import os, re
    pattern = re.compile(r"Expected min height of view.*NSButton")
    read_fd, write_fd = os.pipe()
    real_stderr_fd = os.dup(2)
    os.dup2(write_fd, 2)
    os.close(write_fd)
    def _pump():
        with os.fdopen(read_fd, "rb") as r, os.fdopen(real_stderr_fd, "wb") as w:
            for line in r:
                if not pattern.search(line.decode("utf-8", errors="replace")):
                    w.write(line); w.flush()
    threading.Thread(target=_pump, daemon=True).start()


if __name__ == "__main__":
    if sys.platform == "darwin":
        _filter_macos_button_warnings()
    app = SPTPredictor()
    app.mainloop()
