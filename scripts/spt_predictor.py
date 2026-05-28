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
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
import torch
import yaml
from PIL import Image
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import deeplay as dl
import torch.nn as nn
from trajan.custom_models.classifier import VideoGraphClassifier
from trajan.custom_models.cnn import load_single_crop_cnn_from_checkpoint
from trajan.custom_models.magik import MagikMPM, ImageGraphConv
from trajan.graph import PositionGraphFromTrajectories, VelocityGraphFromTrajectories

from spt_viewer import SPTBase, _filter_macos_button_warnings

# Prediction thresholds
MIN_FRAMES    = 20   # minimum accumulated frames before first prediction
PRED_INTERVAL = 20   # re-predict every N frames

# Crop extraction
CROP_SIZE          = 20    # pixels (CNN input)
PHYSICAL_CROP_HALF = 0.36  # µm — half of the 0.72 µm crop used during training
CHANNEL            = 0     # which channel to use

# Class colours and display names
CLASS_COLORS = {
    "late_endosome":       (220,  60,  60),
    "golgi":               ( 60, 200,  80),
    "postgolgitoendosome": ( 80, 120, 220),
}
CLASS_DISPLAY = {
    "late_endosome":       "late endosome",
    "golgi":               "golgi",
    "postgolgitoendosome": "postgolgi→endo",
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
                    imgs_list.append(crops[1:])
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
# Predictor application
# ---------------------------------------------------------------------------

class SPTPredictor(SPTBase):
    """SPT viewer with real-time CNN-embed particle classification."""

    _TITLE          = "SPT Predictor"
    _STATUS_INITIAL = "Load a .tif, XML and model to begin."
    _FILE_PARTS     = {"tif": "", "xml": "", "model": ""}

    def __init__(self):
        # Initialise predictor-specific state before _build_ui runs in super().__init__
        self.predictor:           ParticlePredictor | None = None
        self._particle_total:     dict[int, int]           = {}
        self._particle_dets:      dict[int, list]          = {}
        self._particle_label:     dict[int, str | None]    = {}
        self._particle_last_pred: dict[int, int]           = {}
        super().__init__()

    # ------------------------------------------------------------------
    # UI hooks
    # ------------------------------------------------------------------

    def _add_extra_top_buttons(self, top):
        self._make_button(top, "Load Model", self._load_model).pack(side="left", padx=4)

    def _build_extra_strips(self):
        legend = tk.Frame(self, bg="#1a1a1a", pady=3)
        legend.pack(fill="x")

        # Left: class legend squares
        for lbl, (r, g, b) in CLASS_COLORS.items():
            tk.Label(legend, text=f"■ {CLASS_DISPLAY[lbl]}",
                     bg="#1a1a1a", fg=f"#{r:02x}{g:02x}{b:02x}",
                     font=self.option_add).pack(side="left", padx=(10, 0))
        tk.Label(legend, text="■ unclassified",
                 bg="#1a1a1a", fg="#aaaaaa",
                 font=self.option_add).pack(side="left", padx=(10, 0))

        # Right: per-class counters, each in its class color
        counter_frame = tk.Frame(legend, bg="#1a1a1a")
        counter_frame.pack(side="right", padx=10)

        self._counter_labels: dict[str, tk.Label] = {}
        self._counter_labels["total"] = tk.Label(
            counter_frame, text="", bg="#1a1a1a", fg="#cccccc", font=self.option_add)
        self._counter_labels["total"].pack(side="left", padx=(0, 8))

        for lbl, (r, g, b) in CLASS_COLORS.items():
            self._counter_labels[lbl] = tk.Label(
                counter_frame, text="", bg="#1a1a1a",
                fg=f"#{r:02x}{g:02x}{b:02x}", font=self.option_add)
            self._counter_labels[lbl].pack(side="left", padx=(0, 8))

        self._counter_labels["none"] = tk.Label(
            counter_frame, text="", bg="#1a1a1a", fg="#aaaaaa", font=self.option_add)
        self._counter_labels["none"].pack(side="left")

    # ------------------------------------------------------------------
    # File loading hooks
    # ------------------------------------------------------------------

    def _on_video_loaded(self, path: str):
        self._reset_prediction_state()
        super()._on_video_loaded(path)  # handles ask-XML checkbox

    def _on_xml_loaded(self):
        self._reset_prediction_state()

    def _index_tracks(self):
        self._dets_by_frame  = {}
        self._particle_total = {}
        for pid, trajectory in enumerate(self.tracks):
            self._particle_total[pid] = len(trajectory)
            for t, x, y in trajectory:
                self._dets_by_frame.setdefault(int(t), []).append((x, y, pid))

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

    def _reset_prediction_state(self):
        self._particle_dets      = {}
        self._particle_label     = {}
        self._particle_last_pred = {}

    # ------------------------------------------------------------------
    # Rendering hooks
    # ------------------------------------------------------------------

    def _on_frame_slide(self, val):
        if int(float(val)) < self.frame_idx:
            self._reset_prediction_state()
        self._refresh_frame()

    def _before_refresh(self, frame_idx: int):
        self._run_predictions(frame_idx)
        self._update_counter(frame_idx)

    def _get_box_color(self, pid) -> tuple:
        lbl = self._particle_label.get(pid)
        return CLASS_COLORS.get(lbl, UNLABELED_COLOR) if lbl else UNLABELED_COLOR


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
            for w in self._counter_labels.values():
                w.config(text="")
            return

        present = {pid for _, _, pid in self._dets_by_frame.get(frame_idx, [])}
        total   = len(present)

        if total == 0:
            self._counter_labels["total"].config(text="0 particles")
            for key, w in self._counter_labels.items():
                if key != "total":
                    w.config(text="")
            return

        counts = {lbl: 0 for lbl in self.predictor.label_order}
        counts["none"] = 0
        for pid in present:
            lbl = self._particle_label.get(pid)
            if lbl in counts:
                counts[lbl] += 1
            else:
                counts["none"] += 1

        self._counter_labels["total"].config(text=f"{total} total")
        for lbl in self.predictor.label_order:
            n       = counts[lbl]
            display = CLASS_DISPLAY.get(lbl, lbl)
            w       = self._counter_labels.get(lbl)
            if w:
                w.config(text=f"{display} {n}/{total} ({100*n/total:.0f}%)")
        n_none = counts["none"]
        self._counter_labels["none"].config(
            text=f"none {n_none}/{total} ({100*n_none/total:.0f}%)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if sys.platform == "darwin":
        _filter_macos_button_warnings()
    app = SPTPredictor()
    app.mainloop()
