"""Train a CropSequenceCNN to classify particle types from video crops.

Each training sample is a full trajectory represented as a variable-length
sequence of single-channel image crops. Spatial features are extracted per
frame with a 2D CNN backbone and averaged over the temporal dimension before
classification.

Usage
-----
    python scripts/train_cnn.py --config configs/cnn.yaml
"""
import argparse
from datetime import datetime
from pathlib import Path

import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from sklearn.metrics import classification_report, confusion_matrix
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset

from trajan.custom_models.cnn import CropSequenceCNN, SingleCropCNN
from trajan.data import TracksDataFrame
from trajan.visualization import (plot_classification_report,
                                  plot_confusion_matrix,
                                  save_classification_report)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _normalize(imgs: torch.Tensor) -> torch.Tensor:
    """2nd–98th percentile normalisation of a crop batch to [0, 1]."""
    lo, hi = torch.quantile(imgs.flatten(), torch.tensor([0.02, 0.98]))
    return ((imgs - lo) / (hi - lo).clamp(min=1e-6)).clamp(0.0, 1.0)


class TrajectoryCropDataset(Dataset):
    """One sample = one trajectory = all its crops (variable length).

    Parameters
    ----------
    tracks : TracksDataFrame
        Must contain a ``crop_idx`` column linking rows to ``crops``.
    crops : np.ndarray of shape ``(N, H, W)`` or ``(N, 1, H, W)``
    label_map : dict[str, int]
        Maps particle type string to integer class index.
    min_length : int
        Trajectories shorter than this are excluded.
    augment : bool
        If True, apply random horizontal and vertical flips.
    """

    def __init__(
        self,
        tracks: TracksDataFrame,
        crops: np.ndarray,
        label_map: dict,
        min_length: int = 5,
        augment: bool = False,
    ) -> None:
        if "crop_idx" not in tracks.columns:
            raise ValueError(
                "tracks DataFrame has no 'crop_idx' column. "
                "Load an npz built with build_video_dataset.py."
            )

        crops_t = torch.tensor(np.asarray(crops, dtype=np.float32))
        if crops_t.ndim == 3:
            crops_t = crops_t.unsqueeze(1)  # (N, 1, H, W)
        self.crops = crops_t
        self.augment = augment

        self.samples: list[tuple[np.ndarray, int]] = []
        for (ptype, *_), grp in tracks.groupby(["type", "set", "label"]):
            idxs = grp.sort_values("frame")["crop_idx"].values
            if len(idxs) < min_length:
                continue
            self.samples.append((idxs, label_map[ptype]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        crop_idxs, label = self.samples[idx]
        imgs = self.crops[crop_idxs]          # (T, 1, H, W)
        imgs = _normalize(imgs)
        if self.augment:
            if torch.rand(1).item() > 0.5:
                imgs = imgs.flip(-1)           # horizontal flip
            if torch.rand(1).item() > 0.5:
                imgs = imgs.flip(-2)           # vertical flip
            angle = float(torch.rand(1).item() * 360.0 - 180.0)
            imgs = TF.rotate(imgs, angle)      # same angle applied to all T frames
        return imgs, label


def _collate(batch):
    """Concatenate variable-length sequences and build batch_idx."""
    imgs_list, labels = zip(*batch)
    batch_idx = torch.cat([
        torch.full((len(imgs),), i, dtype=torch.long)
        for i, imgs in enumerate(imgs_list)
    ])
    imgs = torch.cat(imgs_list, dim=0)         # (total_frames, 1, H, W)
    labels = torch.tensor(labels, dtype=torch.long)
    return imgs, batch_idx, labels


class CropDataset(Dataset):
    """One sample = one detection crop, normalised per-crop.

    Trajectories are kept grouped so that ``resample()`` can pick at most
    ``max_crops_per_traj`` crops per trajectory each epoch, reducing
    intra-trajectory correlation.

    Parameters
    ----------
    tracks : TracksDataFrame
        Must contain a ``crop_idx`` column.
    crops : np.ndarray of shape ``(N, H, W)`` or ``(N, 1, H, W)``
    label_map : dict[str, int]
    augment : bool
    max_crops_per_traj : int or None
        If set, each call to ``resample()`` randomly selects at most this
        many crops per trajectory. ``None`` keeps all crops (no subsampling).
    """

    def __init__(
        self,
        tracks: TracksDataFrame,
        crops: np.ndarray,
        label_map: dict,
        augment: bool = False,
        max_crops_per_traj: int = None,
    ) -> None:
        crops_t = torch.tensor(np.asarray(crops, dtype=np.float32))
        if crops_t.ndim == 3:
            crops_t = crops_t.unsqueeze(1)   # (N, 1, H, W)
        self.crops = crops_t
        self.augment = augment
        self.max_crops_per_traj = max_crops_per_traj

        self._traj_groups: list = []
        for (ptype, *_), grp in tracks.groupby(["type", "set", "label"]):
            if ptype not in label_map:
                continue
            idxs = grp.sort_values("frame")["crop_idx"].values.astype(int)
            self._traj_groups.append((idxs, label_map[ptype]))

        self.resample()

    def resample(self) -> None:
        """Re-draw per-trajectory crop subsets. Call once per epoch."""
        all_idxs, all_labels = [], []
        for idxs, label in self._traj_groups:
            if self.max_crops_per_traj is not None and len(idxs) > self.max_crops_per_traj:
                chosen = np.random.choice(idxs, self.max_crops_per_traj, replace=False)
            else:
                chosen = idxs
            all_idxs.append(chosen)
            all_labels.append(np.full(len(chosen), label, dtype=np.int64))
        self.crop_idxs = np.concatenate(all_idxs)
        self.labels = np.concatenate(all_labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.crops[self.crop_idxs[idx]]   # (1, H, W)
        img = _normalize(img)
        label = int(self.labels[idx])
        if self.augment:
            if torch.rand(1).item() > 0.5:
                img = img.flip(-1)
            if torch.rand(1).item() > 0.5:
                img = img.flip(-2)
            angle = float(torch.rand(1).item() * 360.0 - 180.0)
            img = TF.rotate(img, angle)
        return img, label


# ---------------------------------------------------------------------------
# LightningModule
# ---------------------------------------------------------------------------

class CNNClassifier(L.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        class_weights: torch.Tensor = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, imgs: torch.Tensor, batch_idx: torch.Tensor) -> torch.Tensor:
        return self.model(imgs, batch_idx)

    def _step(self, batch):
        imgs, batch_idx, labels = batch
        logits = self(imgs, batch_idx)
        loss = self.loss_fn(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        return loss, acc, labels.size(0)

    def training_step(self, batch, _):
        loss, acc, bs = self._step(batch)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)
        self.log("train_acc",  acc,  on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)
        return loss

    def validation_step(self, batch, _):
        loss, acc, bs = self._step(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)
        self.log("val_acc",  acc,  on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )


class CropCNNClassifier(L.LightningModule):
    """Lightning wrapper for SingleCropCNN (per-crop, no batch_idx)."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        class_weights: torch.Tensor = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        return self.model(imgs)

    def _step(self, batch):
        imgs, labels = batch
        logits = self(imgs)
        loss = self.loss_fn(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        return loss, acc, labels.size(0)

    def training_step(self, batch, _):
        loss, acc, bs = self._step(batch)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)
        self.log("train_acc",  acc,  on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)
        return loss

    def validation_step(self, batch, _):
        loss, acc, bs = self._step(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)
        self.log("val_acc",  acc,  on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

class ResampleCallback(L.Callback):
    """Re-draw per-trajectory crop subsets at the start of every train epoch."""

    def __init__(self, dataset: CropDataset) -> None:
        self.dataset = dataset

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self.dataset.resample()


def _batch_to_device(batch, device):
    if isinstance(batch, (list, tuple)):
        return type(batch)(_batch_to_device(b, device) for b in batch)
    return batch.to(device) if isinstance(batch, torch.Tensor) else batch


class EpochEvalCallback(L.Callback):
    """Log loss and accuracy on a held-out loader at the end of every epoch."""

    def __init__(self, loader: DataLoader, prefix: str = "test") -> None:
        self.loader = loader
        self.prefix = prefix

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        pl_module.eval()
        total_loss, total_acc, total_n = 0.0, 0.0, 0
        device = pl_module.device
        with torch.no_grad():
            for batch in self.loader:
                batch = _batch_to_device(batch, device)
                loss, acc, bs = pl_module._step(batch)
                total_loss += loss.item() * bs
                total_acc += acc.item() * bs
                total_n += bs
        pl_module.train()
        if total_n > 0:
            pl_module.log(f"{self.prefix}_loss", total_loss / total_n, prog_bar=True, on_step=False, on_epoch=True)
            pl_module.log(f"{self.prefix}_acc",  total_acc  / total_n, prog_bar=True, on_step=False, on_epoch=True)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate(classifier: CNNClassifier, loader: DataLoader, display_labels: list):
    classifier.eval()
    truth_all, preds_all = [], []
    with torch.no_grad():
        for imgs, batch_idx, labels in loader:
            logits = classifier(imgs, batch_idx)
            preds_all.append(logits.argmax(dim=1))
            truth_all.append(labels)
    truth = torch.cat(truth_all).numpy()
    preds = torch.cat(preds_all).numpy()
    report = classification_report(truth, preds, target_names=display_labels, output_dict=True)
    report_df = pd.DataFrame(report).T.round(2)
    cm = confusion_matrix(truth, preds)
    cm_df = pd.DataFrame(cm, index=display_labels, columns=display_labels)
    return report_df, cm_df


def evaluate_crops(classifier: CropCNNClassifier, loader: DataLoader, display_labels: list):
    classifier.eval()
    truth_all, preds_all = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            preds_all.append(classifier(imgs).argmax(dim=1))
            truth_all.append(labels)
    truth = torch.cat(truth_all).numpy()
    preds = torch.cat(preds_all).numpy()
    report = classification_report(truth, preds, target_names=display_labels, output_dict=True)
    report_df = pd.DataFrame(report).T.round(2)
    cm = confusion_matrix(truth, preds)
    cm_df = pd.DataFrame(cm, index=display_labels, columns=display_labels)
    return report_df, cm_df



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def plot_training_curves(metrics_csv: Path, run_dir: Path) -> None:
    """Read CSVLogger metrics and save loss + accuracy training curves."""
    df = pd.read_csv(metrics_csv)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, metric in zip(axes, ["loss", "acc"]):
        for split in ["train", "val", "test"]:
            col = f"{split}_{metric}"
            if col in df.columns:
                rows = df[["epoch", col]].dropna()
                if not rows.empty:
                    ax.plot(rows["epoch"], rows[col], label=split)
        ax.set_xlabel("Epoch")
        ax.set_title(metric.capitalize())
        ax.legend()

    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_split_summary(train_data, val_data=None, test_data=None) -> None:
    train_desc = train_data.describe_tracks(print_msg=False)
    val_desc   = val_data.describe_tracks(print_msg=False) if val_data is not None else {}
    test_desc  = test_data.describe_tracks(print_msg=False) if test_data is not None else {}
    classes = train_desc["particle_types"]

    col_w = max(len(c) for c in classes) + 2
    header = f"  {'Class':<{col_w}}  {'Train recs':>10}  {'Train tracks':>12}  {'Avg len':>7}"
    if val_data is not None:
        header += f"  {'Val recs':>9}  {'Val tracks':>10}  {'Avg len':>7}"
    if test_data is not None:
        header += f"  {'Test recs':>9}  {'Test tracks':>11}  {'Avg len':>7}"

    title_parts = ["Train"]
    if val_data is not None:
        title_parts.append("Val")
    if test_data is not None:
        title_parts.append("Test")
    print(f"\n{' / '.join(title_parts)} split:")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for cls in classes:
        tr = train_desc.get(cls, {})
        row = (
            f"  {cls:<{col_w}}  {tr.get('n_recordings', 0):>10}  "
            f"{tr.get('n_tracks', 0):>12}  {tr.get('avg_track_len', 0):>7.1f}"
        )
        if val_data is not None:
            va = val_desc.get(cls, {})
            row += (
                f"  {va.get('n_recordings', 0):>9}  "
                f"{va.get('n_tracks', 0):>10}  {va.get('avg_track_len', 0):>7.1f}"
            )
        if test_data is not None:
            te = test_desc.get(cls, {})
            row += (
                f"  {te.get('n_recordings', 0):>9}  "
                f"{te.get('n_tracks', 0):>11}  {te.get('avg_track_len', 0):>7.1f}"
            )
        print(row)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(cfg: dict) -> None:
    L.seed_everything(cfg.get("seed", 42))

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    data, crops = TracksDataFrame.load_npz(cfg["data"]["video_path"])
    if crops is None:
        raise ValueError("The npz file contains no crops.")

    data.frame_rate = cfg["data"].get("frame_rate", None)
    desc = data.describe_tracks(print_msg=False)
    display_labels = desc["particle_types"]
    label_map = {name: i for i, name in enumerate(display_labels)}

    test_tracks_cfg = cfg["data"].get("test_tracks")
    if test_tracks_cfg is not None:
        remaining_data, test_data = data.split_train_test_manual(test_tracks_cfg)
    else:
        remaining_data, test_data = data, None

    val_tracks_cfg = cfg["data"].get("val_tracks")
    val_size = cfg["data"].get("val_size", cfg["data"].get("test_size", 0.25))
    if val_tracks_cfg:
        train_data, val_data = remaining_data.split_train_test_manual(val_tracks_cfg)
    elif val_size:
        train_data, val_data = remaining_data.split_train_test(
            test_size=float(val_size), seed=cfg.get("seed", 42)
        )
    else:
        train_data, val_data = remaining_data, None

    print_split_summary(train_data, val_data, test_data)

    mode = cfg["data"].get("mode", "trajectory")
    cnn_cfg = cfg.get("model", {})
    batch_size = cfg["training"].get("batch_size", 32)
    lr = float(cfg["training"].get("lr", 1e-3))
    weight_decay = float(cfg["training"].get("weight_decay", 1e-4))
    min_length = cfg["data"].get("min_length", 5)

    if mode == "crop":
        max_crops_per_traj = cfg["data"].get("max_crops_per_traj", None)
        train_ds = CropDataset(train_data, crops, label_map, augment=True, max_crops_per_traj=max_crops_per_traj)
        val_ds   = CropDataset(val_data, crops, label_map, augment=False) if val_data is not None else None
        size_msg = f"train: {len(train_ds)}" + (f", val: {len(val_ds)}" if val_ds else "")
        print(f"\nDataset sizes — {size_msg}")

        if cfg["training"].get("weighted_loss", False):
            counts = np.bincount(train_ds.labels, minlength=len(display_labels)).astype(float)
            class_weights = torch.tensor(
                len(train_ds.labels) / (len(display_labels) * counts), dtype=torch.float
            )
            print(f"Class weights: { {k: round(float(v), 3) for k, v in zip(display_labels, class_weights)} }")
        else:
            class_weights = None

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False) if val_ds is not None else None

        inner_model = SingleCropCNN(
            channels=tuple(cnn_cfg.get("channels", [16, 32, 64])),
            embed_dim=cnn_cfg.get("embed_dim", 128),
            num_classes=len(display_labels),
            dropout=cnn_cfg.get("dropout", 0.3),
        )
        classifier = CropCNNClassifier(
            model=inner_model, lr=lr, weight_decay=weight_decay, class_weights=class_weights
        )

    else:  # trajectory
        train_ds = TrajectoryCropDataset(train_data, crops, label_map, min_length=min_length, augment=True)
        val_ds   = TrajectoryCropDataset(val_data, crops, label_map, min_length=min_length, augment=False) if val_data is not None else None
        size_msg = f"train: {len(train_ds)}" + (f", val: {len(val_ds)}" if val_ds else "")
        print(f"\nDataset sizes — {size_msg}")

        if cfg["training"].get("weighted_loss", False):
            train_labels = [label for _, label in train_ds.samples]
            counts = np.bincount(train_labels, minlength=len(display_labels)).astype(float)
            class_weights = torch.tensor(
                len(train_labels) / (len(display_labels) * counts), dtype=torch.float
            )
            print(f"Class weights: { {k: round(float(v), 3) for k, v in zip(display_labels, class_weights)} }")
        else:
            class_weights = None

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  collate_fn=_collate)
        val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate) if val_ds is not None else None

        inner_model = CropSequenceCNN(
            channels=tuple(cnn_cfg.get("channels", [16, 32, 64])),
            embed_dim=cnn_cfg.get("embed_dim", 128),
            num_classes=len(display_labels),
            dropout=cnn_cfg.get("dropout", 0.3),
        )
        classifier = CNNClassifier(
            model=inner_model, lr=lr, weight_decay=weight_decay, class_weights=class_weights
        )

    # ------------------------------------------------------------------
    # Test loader (built early so the per-epoch callback can use it)
    # ------------------------------------------------------------------
    if test_data is not None:
        if mode == "crop":
            test_ds = CropDataset(test_data, crops, label_map, augment=False)
            test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        else:
            test_ds = TrajectoryCropDataset(test_data, crops, label_map, min_length=min_length, augment=False)
            test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)
    else:
        test_loader = None

    # ------------------------------------------------------------------
    # Run directory & callbacks
    # ------------------------------------------------------------------
    run_dir = Path(cfg.get("output_dir", "runs/cnn")) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = CSVLogger(save_dir=str(run_dir.parent), name="", version=run_dir.name)

    # Resolve early-stopping config (support both nested and legacy flat keys).
    es_cfg = cfg["training"].get("early_stopping") or {}
    if not es_cfg and "patience" in cfg["training"]:
        # backward-compat: top-level patience/min_delta
        es_cfg = {
            "monitor": "val_loss" if val_data is not None else "train_loss",
            "patience": cfg["training"]["patience"],
            "min_delta": cfg["training"].get("min_delta", 1e-4),
        }
    es_monitor = es_cfg.get("monitor")   # None = disabled
    best_model_cfg = cfg["training"].get("best_model", "checkpoint")

    # When monitor is set, always save the best checkpoint regardless of best_model.
    # best_model only controls which model is used for evaluation at the end.
    if es_monitor is not None:
        checkpoint_cb = ModelCheckpoint(dirpath=run_dir, monitor=es_monitor, mode="min", save_top_k=1, save_last=True)
    else:
        checkpoint_cb = ModelCheckpoint(dirpath=run_dir, save_last=True, save_top_k=0)

    callbacks = [checkpoint_cb]
    if es_monitor is not None:
        callbacks.append(EarlyStopping(
            monitor=es_monitor, mode="min",
            patience=int(es_cfg.get("patience", 10)),
            min_delta=float(es_cfg.get("min_delta", 1e-4)),
        ))
    if test_loader is not None:
        callbacks.append(EpochEvalCallback(test_loader, prefix="test"))
    if mode == "crop":
        callbacks.append(ResampleCallback(train_ds))

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    trainer = L.Trainer(
        max_epochs=cfg["training"].get("num_epochs", 50),
        accelerator="auto",
        callbacks=callbacks,
        logger=logger,
    )
    if val_loader is not None:
        trainer.fit(classifier, train_loader, val_loader)
    else:
        trainer.fit(classifier, train_loader)

    metrics_csv = Path(trainer.logger.log_dir) / "metrics.csv"
    if metrics_csv.exists():
        plot_training_curves(metrics_csv, run_dir)
    hparams_yaml = Path(trainer.logger.log_dir) / "hparams.yaml"
    if hparams_yaml.exists():
        hparams_yaml.unlink()

    cfg["training"]["actual_epochs"] = trainer.current_epoch + 1

    class _InlineListDumper(yaml.Dumper):
        pass
    _InlineListDumper.add_representer(
        list,
        lambda dumper, data: dumper.represent_sequence(
            "tag:yaml.org,2002:seq", data, flow_style=True
        ),
    )
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, Dumper=_InlineListDumper, default_flow_style=False, sort_keys=False)

    # ------------------------------------------------------------------
    # Load best checkpoint and evaluate
    # ------------------------------------------------------------------
    LitClass = CropCNNClassifier if mode == "crop" else CNNClassifier
    if best_model_cfg == "last":
        best = classifier
    elif checkpoint_cb.best_model_path:
        best = LitClass.load_from_checkpoint(
            checkpoint_cb.best_model_path, model=inner_model, class_weights=class_weights
        )
    else:
        best = classifier
    eval_fn = evaluate_crops if mode == "crop" else evaluate

    loaders = [(train_loader, "train")]
    if val_loader is not None:
        loaders.append((val_loader, "val"))
    if test_loader is not None:
        loaders.append((test_loader, "test"))

    for loader, split in loaders:
        split_dir = run_dir / split
        split_dir.mkdir(exist_ok=True)
        report_df, cm_df = eval_fn(best, loader, display_labels)
        print(f"\n--- {split} ---")
        print(report_df.to_string())

        fig = plot_confusion_matrix(cm_df, display_labels)
        fig.savefig(split_dir / "confusion_matrix.png", bbox_inches="tight", dpi=150)
        plt.close(fig)
        cm_df.to_csv(split_dir / "confusion_matrix.csv")

        fig = plot_classification_report(report_df)
        fig.savefig(split_dir / "classification_report.png", bbox_inches="tight", dpi=150)
        plt.close(fig)
        save_classification_report(report_df, split_dir / "classification_report.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cnn.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run(cfg)
