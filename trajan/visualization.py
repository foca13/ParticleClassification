import networkx as nx
import matplotlib.pyplot as plt
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from pathlib import Path


def plot_training_curves(metrics_csv: Path, run_dir: Path) -> None:
    """Read CSVLogger metrics.csv and save loss + accuracy training curves.

    Handles both plain column names (train_loss, train_acc — CNN trainer) and
    deeplay epoch-suffixed names (train_loss_epoch, trainMulticlassAccuracy_epoch —
    GNN trainer). Test curves logged via pl_module.log() are included automatically.
    """
    df = pd.read_csv(metrics_csv)

    _LOSS_COLS = {
        "train": ["train_loss", "train_loss_epoch"],
        "val":   ["val_loss",   "val_loss_epoch"],
        "test":  ["test_loss"],
    }
    _ACC_COLS = {
        "train": ["train_acc", "trainMulticlassAccuracy_epoch"],
        "val":   ["val_acc",   "valMulticlassAccuracy_epoch"],
        "test":  ["test_acc"],
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (title, col_map) in zip(axes, [("Loss", _LOSS_COLS), ("Accuracy", _ACC_COLS)]):
        for split, candidates in col_map.items():
            col = next((c for c in candidates if c in df.columns), None)
            if col is None:
                continue
            rows = df[["epoch", col]].dropna()
            if not rows.empty:
                ax.plot(rows["epoch"], rows[col], label=split)
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        ax.legend()

    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm_df: pd.DataFrame, display_labels: list) -> plt.Figure:
    """Plot raw and normalized confusion matrices side by side.

    Parameters
    ----------
    cm_df : pd.DataFrame
        Confusion matrix as a DataFrame with class labels as index and columns.
    display_labels : list
        Class names to display on the axes.

    Returns
    -------
    plt.Figure
        Figure containing raw (counts) and normalized (recall) confusion matrices.
    """
    cm = cm_df.values
    cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(
        ax=axes[0], cmap='Blues'
    )
    axes[0].set_title('Counts')

    ConfusionMatrixDisplay(cm_normalized, display_labels=display_labels).plot(
        ax=axes[1], cmap='Blues', values_format='.2f'
    )
    axes[1].set_title('normalized')

    plt.tight_layout()
    return fig


def plot_classification_report(report_df: pd.DataFrame) -> plt.Figure:
    """Plot a classification report table and return the figure."""
    accuracy = report_df.loc["accuracy", "f1-score"]
    plot_df = report_df.drop("accuracy")

    fig, ax = plt.subplots(figsize=(8, 2.5))
    ax.axis("off")
    table = ax.table(
        cellText=plot_df.values,
        rowLabels=plot_df.index,
        colLabels=plot_df.columns,
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    ax.text(
        -0.164, 0.1,
        f"accuracy: {accuracy:.2f}",
        transform=ax.transAxes,
        fontsize=10,
        va="bottom",
        ha="left",
    )
    return fig


def save_classification_report(report_df: pd.DataFrame, path: Path) -> None:
    """Save a classification report to CSV, appending the accuracy row cleanly."""
    accuracy = report_df.loc["accuracy", "f1-score"]
    report_df.drop("accuracy").to_csv(path)
    with open(path, "a") as f:
        f.write(f"\naccuracy,{accuracy:.2f}")


def plot_graph(graph: Data, to_undirected: bool = True, axis: bool = True, node_size: int = 30):
    """Plot a PyG Data object as a networkx graph.

    Parameters
    ----------
    graph : Data
        PyG Data object with edge_index and optionally x containing
        node coordinates in the first two columns.
    to_undirected : bool, optional
        If True, edges are treated as undirected. Default is True.
    node_size : int, optional
        Size of the nodes in the plot. Default is 30.

    Returns
    -------
    tuple[Figure, Axes]
        The matplotlib figure and axes containing the plot.
    """

    fig, ax = plt.subplots()

    G = to_networkx(graph, to_undirected=to_undirected)

    # Use node positions from x if available, otherwise spring layout
    if graph.x is not None:
        pos = {i: graph.x[i, :2].numpy() for i in range(graph.num_nodes)}
    else:
        pos = nx.spring_layout(G)

    nx.draw_networkx(G, pos=pos, ax=ax, node_size=node_size, node_color="steelblue", with_labels=False)

    if axis:
        ax.set_axis_on()
        ax.tick_params(left=True, bottom=True, labelleft=True, labelbottom=True)

    return fig, ax