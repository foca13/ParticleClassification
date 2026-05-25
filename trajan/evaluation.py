from pathlib import Path

import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch_geometric.data import Batch

from trajan.dataset import _normalize_imgs
from trajan.visualization import (
    plot_classification_report,
    plot_confusion_matrix,
    save_classification_report,
)


class GraphEpochEvalCallback(L.Callback):
    """Log loss and accuracy on a held-out graph loader at the end of every epoch."""

    def __init__(self, loader, prefix: str = "test", training_mode: str = "graph") -> None:
        self.loader = loader
        self.prefix = prefix
        self.training_mode = training_mode

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        pl_module.eval()
        total_loss, correct, total_n = 0.0, 0, 0
        with torch.no_grad():
            for batch in self.loader:
                if self.training_mode in ("video", "late_fusion"):
                    graph, imgs = batch
                    y_hat = pl_module(graph, imgs)
                    y = graph.y
                else:
                    y_hat = pl_module(batch)
                    y = batch.y
                loss = pl_module.compute_loss(y_hat, y)
                bs = y.size(0)
                total_loss += loss.item() * bs
                correct += (y_hat.argmax(dim=1) == y).sum().item()
                total_n += bs
        pl_module.train()
        if total_n > 0:
            pl_module.log(f"{self.prefix}_loss", total_loss / total_n, prog_bar=True, on_step=False, on_epoch=True)
            pl_module.log(f"{self.prefix}_acc",  correct / total_n,     prog_bar=True, on_step=False, on_epoch=True)


def evaluate(model, val_loader, display_labels, mode="graph"):
    """Run inference and return classification metrics.

    Parameters
    ----------
    model : dl.CategoricalClassifier or VideoGraphClassifier
    val_loader : DataLoader
    display_labels : list[str]
        Class names in the order used by the model's output logits.
    mode : str
        ``"graph"`` for trajectory-only model, ``"video"`` or ``"late_fusion"``
        for image+graph models.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        report_df, cm_df
    """
    model.eval()
    truth, preds = [], []
    with torch.no_grad():
        for batch in val_loader:
            if mode in ("video", "late_fusion"):
                graph, imgs = batch
                y_pred = torch.argmax(model(graph, imgs), dim=1)
                truth.append(graph.y)
            else:
                y_pred = torch.argmax(model(batch), dim=1)
                truth.append(batch.y)
            preds.append(y_pred)

    truth = torch.concat(truth).numpy()
    preds = torch.concat(preds).numpy()

    report = classification_report(truth, preds, target_names=display_labels, output_dict=True)
    report_df = pd.DataFrame(report).T.round(2)

    cm = confusion_matrix(truth, preds)
    cm_df = pd.DataFrame(cm, index=display_labels, columns=display_labels)

    return report_df, cm_df


def _save_eval(model, loader, display_labels: list, mode: str, out_dir: Path, tag: str = "") -> None:
    """Run subgraph-sampled inference on loader and save confusion matrix + classification report."""
    out_dir.mkdir(exist_ok=True)
    report_df, cm_df = evaluate(model, loader, display_labels, mode=mode)
    suffix = f" ({tag})" if tag else ""
    print(f"\n--- {out_dir.name}{suffix} ---")
    print(report_df.to_string())
    fig = plot_confusion_matrix(cm_df, display_labels)
    fig.savefig(out_dir / "confusion_matrix.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    cm_df.to_csv(out_dir / "confusion_matrix.csv")
    fig = plot_classification_report(report_df)
    fig.savefig(out_dir / "classification_report.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    save_classification_report(report_df, out_dir / "classification_report.csv")


def evaluate_full_trajectories(model, val_dataset, display_labels, training_mode, out_dir):
    """Run inference on complete trajectories without subgraph sampling.

    Each trajectory in ``val_dataset.graph_dataset`` is processed in full and
    passed through the model as a single-graph batch. Results are written to
    ``out_dir`` as CSV files and a confusion-matrix heatmap.

    Parameters
    ----------
    model : dl.CategoricalClassifier
    val_dataset : _GraphDatasetBase
    display_labels : list[str]
    training_mode : str
        ``"video"`` or ``"graph"``.
    out_dir : Path
    """
    model.eval()
    truth, preds = [], []

    with torch.no_grad():
        for graph in val_dataset.graph_dataset:
            processed = val_dataset._process_subgraph(graph.clone())
            batch = Batch.from_data_list([processed])

            if training_mode in ("video", "late_fusion"):
                imgs = val_dataset.crops[graph.crop_idx]
                imgs = _normalize_imgs(imgs)
                y_hat = model(batch, imgs)
            else:
                y_hat = model(batch)

            preds.append(torch.argmax(y_hat, dim=1).item())
            truth.append(graph.graph_label.item())

    truth = np.array(truth)
    preds = np.array(preds)

    report = classification_report(truth, preds, target_names=display_labels, output_dict=True)
    report_df = pd.DataFrame(report).T.round(2)

    cm = confusion_matrix(truth, preds)
    cm_df = pd.DataFrame(cm, index=display_labels, columns=display_labels)

    out_dir.mkdir(exist_ok=True)

    save_classification_report(report_df, out_dir / "full_traj_report.csv")
    cm_df.to_csv(out_dir / "full_traj_confusion_matrix.csv")

    fig = plot_confusion_matrix(cm_df, display_labels)
    fig.savefig(out_dir / "full_traj_confusion_matrix.png")
    plt.close(fig)

    fig = plot_classification_report(report_df)
    fig.savefig(out_dir / "full_traj_report.png")
    plt.close(fig)

    print(f"\nFull-trajectory results ({out_dir.name}):")
    print(report_df.to_string())

    return report_df, cm_df
