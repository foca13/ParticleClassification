"""Train classical ML classifiers (SVM, RF) using the same 8 CV splits as the GNN models.

Training samples are subtrajectory windows of length uniformly sampled from Dt_range,
matching the GNN subgraph-sampling protocol. Test evaluation is done on both:
  1. Subgraph-sampled windows  (Dt ∈ Dt_range, multiple windows per trajectory)
  2. Full trajectories         (one feature vector per complete trajectory)

Results per split are saved to runs/classical_split_N/:
  train/   — subgraph-sampled training-set evaluation
  test/    — subgraph-sampled and full-trajectory test-set evaluation
  models/  — fitted pipeline objects (joblib)

Usage
-----
    python scripts/train_classical.py               # all 8 splits
    python scripts/train_classical.py --from-split 3
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from trajan.data import TracksDataFrame
from trajan.features import compute_trajectory_features
from trajan.visualization import plot_confusion_matrix, plot_classification_report, save_classification_report

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

VIDEO_PATH = "data/cytoplasmic/video_crops/video_crops_20.npz"
DT_RANGE   = (30, 120)
FRAME_RATE = 10
SEED       = 42

FEATURE_COLS = [
    "mean_speed", "std_speed", "alpha", "diffusion_coeff", "confinement_index",
    "radius_of_gyration", "max_displacement", "net_displacement",
    "confinement_ratio", "pause_fraction",
    "velocity_autocorr_lag1", "vacf_decay", "straightness",
    "mean_turning_angle", "std_turning_angle",
    "directionality_ratio_short", "directionality_ratio_mid",
    "mean_local_alpha", "std_local_alpha", "range_local_alpha",
    "non_gaussianity", "kurtosis", "turning_angle_entropy",
    "asymmetry",
]

DATASET_SIZE_MULTIPLIER = 3   # same as GNN config

# Splits — identical to train_all_splits.py
SPLITS = [
    {  # 1
        "late_endosome":       [2, 5, 9, 11],
        "golgi":               [22],
        "postgolgitoendosome": [24, 26, 29],
    },
    {  # 2
        "late_endosome":       [0, 3, 6, 16],
        "golgi":               [23],
        "postgolgitoendosome": [27, 32],
    },
    {  # 3
        "late_endosome":       [0, 4, 9, 10],
        "golgi":               [18, 20, 21],
        "postgolgitoendosome": [24, 28, 29],
    },
    {  # 4
        "late_endosome":       [1, 13, 14],
        "golgi":               [18, 19, 21],
        "postgolgitoendosome": [31],
    },
    {  # 5
        "late_endosome":       [2, 4, 6, 12],
        "golgi":               [17, 19, 20],
        "postgolgitoendosome": [26, 28, 30],
    },
    {  # 6
        "late_endosome":       [3, 5, 7, 15],
        "golgi":               [17, 20, 21],
        "postgolgitoendosome": [25, 30, 33],
    },
    {  # 7
        "late_endosome":       [8, 11, 14],
        "golgi":               [19, 23],
        "postgolgitoendosome": [28, 31],
    },
    {  # 8
        "late_endosome":       [1, 10, 15],
        "golgi":               [18, 22],
        "postgolgitoendosome": [24, 32],
    },
]


# ---------------------------------------------------------------------------
# Trajectory helpers
# ---------------------------------------------------------------------------

def extract_trajectories(df: TracksDataFrame) -> list[dict]:
    """Return a list of dicts with keys 'coords', 'label', 'set'."""
    trajs = []
    for (set_id, label_id), grp in df.groupby(["set", "label"]):
        grp_sorted = grp.sort_values("frame")
        coords = grp_sorted[["x", "y"]].values.astype(np.float64)
        if len(coords) < 2:
            continue
        trajs.append({
            "coords": coords,
            "type":   grp_sorted["type"].iloc[0],
            "set":    set_id,
        })
    return trajs


def sample_windows(coords: np.ndarray, Dt_range: tuple, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Sample n random subtrajectory windows of length in Dt_range."""
    T = len(coords)
    Dt_min, Dt_max = Dt_range
    if T < Dt_min:
        return []
    windows = []
    for _ in range(n):
        Dt = rng.integers(Dt_min, min(Dt_max, T) + 1)
        start = rng.integers(0, T - Dt + 1)
        windows.append(coords[start : start + Dt])
    return windows


def featurise(windows: list[np.ndarray], label: str, frame_rate: float) -> pd.DataFrame:
    rows = []
    for coords in windows:
        feat = compute_trajectory_features(coords, frame_rate=frame_rate)
        feat["type"] = label
        rows.append(feat)
    return pd.DataFrame(rows)


def build_feature_matrix(trajs: list[dict], n_per_track: int, Dt_range: tuple,
                         frame_rate: float, rng: np.random.Generator) -> pd.DataFrame:
    parts = []
    for t in trajs:
        windows = sample_windows(t["coords"], Dt_range, n_per_track, rng)
        if windows:
            parts.append(featurise(windows, t["type"], frame_rate))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def build_full_feature_matrix(trajs: list[dict], frame_rate: float) -> pd.DataFrame:
    rows = []
    for t in trajs:
        if len(t["coords"]) < 2:
            continue
        feat = compute_trajectory_features(t["coords"], frame_rate=frame_rate)
        feat["type"] = t["type"]
        rows.append(feat)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def make_rf() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1
        )),
    ])


def make_svm_tuned(X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    base = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)),
    ])
    param_grid = {
        "model__C":     [0.01, 0.1, 1, 10, 100],
        "model__gamma": ["scale", 1e-3, 1e-2, 1e-1],
    }
    gs = GridSearchCV(base, param_grid, cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                      scoring="balanced_accuracy", n_jobs=-1, refit=True)
    gs.fit(X_train, y_train)
    print(f"    SVM best params: {gs.best_params_}  CV bal-acc: {gs.best_score_:.3f}")
    return gs.best_estimator_


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def save_results(y_true: np.ndarray, y_pred: np.ndarray,
                 display_labels: list, out_dir: Path, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    report = classification_report(y_true, y_pred, target_names=display_labels, output_dict=True)
    report_df = pd.DataFrame(report).T.round(3)

    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=display_labels, columns=display_labels)

    print(f"\n  [{tag}]")
    print(report_df.to_string())

    fig = plot_confusion_matrix(cm_df, display_labels)
    fig.savefig(out_dir / f"{tag}_confusion_matrix.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    cm_df.to_csv(out_dir / f"{tag}_confusion_matrix.csv")

    fig = plot_classification_report(report_df)
    fig.savefig(out_dir / f"{tag}_classification_report.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    save_classification_report(report_df, out_dir / f"{tag}_classification_report.csv")


def evaluate_model(model: Pipeline, X: np.ndarray, y_encoded: np.ndarray,
                   le: LabelEncoder, display_labels: list,
                   out_dir: Path, tag: str) -> None:
    y_pred_enc = model.predict(X)
    save_results(y_encoded, y_pred_enc, display_labels, out_dir, tag)


# ---------------------------------------------------------------------------
# Feature analysis (run once on the full dataset)
# ---------------------------------------------------------------------------

def plot_feature_analysis(data: TracksDataFrame, out_dir: Path, n_top: int = 10) -> None:
    """Compute features on all full trajectories, rank by ANOVA F-score,
    and save distribution plots and a correlation matrix for the top features."""
    print("\nComputing full-trajectory features for feature analysis …")
    trajs = extract_trajectories(data)
    feat_df = build_full_feature_matrix(trajs, FRAME_RATE).dropna(subset=FEATURE_COLS)
    if feat_df.empty:
        print("  No features computed, skipping analysis.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    display_labels = data.describe_tracks()["particle_types"]
    le = LabelEncoder().fit(display_labels)
    y = le.transform(feat_df["type"].values)
    X = feat_df[FEATURE_COLS].values

    # Rank features by ANOVA F-statistic (between-class vs within-class variance)
    f_scores, _ = f_classif(X, y)
    top_idx = np.argsort(f_scores)[::-1][:n_top]
    top_features = [FEATURE_COLS[i] for i in top_idx]
    top_f_scores = f_scores[top_idx]

    print(f"  Top {n_top} features by ANOVA F-score:")
    for feat, score in zip(top_features, top_f_scores):
        print(f"    {feat:<35s} F={score:.1f}")

    # ── Distribution plots ────────────────────────────────────────────────
    n_cols = 5
    n_rows = int(np.ceil(n_top / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    axes = axes.flatten()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for ax_i, (feat, f_score) in enumerate(zip(top_features, top_f_scores)):
        ax = axes[ax_i]
        for cls_i, cls in enumerate(display_labels):
            vals = feat_df[feat_df["type"] == cls][feat].dropna().values
            ax.hist(vals, bins=25, alpha=0.5, density=True,
                    label=cls, color=colors[cls_i % len(colors)])
        ax.set_title(f"{feat}\n(F={f_score:.1f})", fontsize=8)
        ax.set_xlabel("")
        ax.tick_params(labelsize=7)
        if ax_i == 0:
            ax.legend(fontsize=7)

    for j in range(ax_i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Top {n_top} features by ANOVA F-score (full trajectories)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "top_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Correlation matrix of top features ───────────────────────────────
    corr = feat_df[top_features].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm",
        vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8},
        linewidths=0.3,
        xticklabels=[f.replace("_", "\n") for f in top_features],
        yticklabels=[f.replace("_", "\n") for f in top_features],
    )
    ax.set_title(f"Feature correlation matrix — top {n_top} by ANOVA F-score")
    fig.tight_layout()
    fig.savefig(out_dir / "top_feature_correlation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    feat_df[top_features + ["type"]].to_csv(out_dir / "top_features.csv", index=False)
    print(f"  Saved to {out_dir}/")


# ---------------------------------------------------------------------------
# Per-split training
# ---------------------------------------------------------------------------

def run_split(split_idx: int, split: dict, data: TracksDataFrame) -> None:
    n = split_idx + 1
    print(f"\n{'─'*60}")
    print(f"Split {n}/{len(SPLITS)}")
    print(f"{'─'*60}")

    rng = np.random.default_rng(SEED + split_idx)
    out_root = Path(f"runs/classical_split_{n}")
    out_root.mkdir(parents=True, exist_ok=True)

    # ── Data split ──────────────────────────────────────────────────────────
    train_data, test_data = data.split_train_test_manual(split)

    train_trajs = extract_trajectories(train_data)
    test_trajs  = extract_trajectories(test_data)

    total_train_frames = sum(len(t["coords"]) for t in train_trajs)
    mean_dt = np.mean(DT_RANGE)
    n_train_samples_total = int(DATASET_SIZE_MULTIPLIER * total_train_frames / mean_dt)
    n_per_train_track = max(1, n_train_samples_total // max(1, len(train_trajs)))

    total_test_frames = sum(len(t["coords"]) for t in test_trajs)
    n_test_samples_total = int(5 * DATASET_SIZE_MULTIPLIER * total_test_frames / mean_dt)
    n_per_test_track = max(1, n_test_samples_total // max(1, len(test_trajs)))

    print(f"  Train: {len(train_trajs)} trajectories → {n_per_train_track} windows/track "
          f"(≈{n_train_samples_total} total)")
    print(f"  Test:  {len(test_trajs)} trajectories → {n_per_test_track} windows/track "
          f"(≈{n_test_samples_total} total) + full trajectories")

    # ── Feature matrices ────────────────────────────────────────────────────
    train_df = build_feature_matrix(train_trajs, n_per_train_track, DT_RANGE, FRAME_RATE, rng)
    test_sub_df = build_feature_matrix(test_trajs, n_per_test_track, DT_RANGE, FRAME_RATE, rng)
    test_full_df = build_full_feature_matrix(test_trajs, FRAME_RATE)

    train_df = train_df.dropna(subset=FEATURE_COLS)
    test_sub_df = test_sub_df.dropna(subset=FEATURE_COLS)
    test_full_df = test_full_df.dropna(subset=FEATURE_COLS)

    display_labels = data.describe_tracks()["particle_types"]
    le = LabelEncoder().fit(display_labels)

    X_train  = train_df[FEATURE_COLS].values
    y_train  = le.transform(train_df["type"].values)
    X_test_s = test_sub_df[FEATURE_COLS].values
    y_test_s = le.transform(test_sub_df["type"].values)
    X_test_f = test_full_df[FEATURE_COLS].values
    y_test_f = le.transform(test_full_df["type"].values)

    # ── Train ────────────────────────────────────────────────────────────────
    print("\n  Training Random Forest …")
    rf = make_rf()
    rf.fit(X_train, y_train)

    print("  Tuning SVM …")
    svm = make_svm_tuned(X_train, y_train)

    joblib.dump(rf,  out_root / "random_forest.joblib")
    joblib.dump(svm, out_root / "svm_tuned.joblib")

    # ── Evaluate ─────────────────────────────────────────────────────────────
    for model_name, model in [("rf", rf), ("svm", svm)]:
        model_dir = out_root / model_name

        # Train (subgraph-sampled)
        evaluate_model(model, X_train, y_train, le, display_labels,
                       model_dir / "train", "subgraph_sampled")

        # Test — subgraph-sampled
        evaluate_model(model, X_test_s, y_test_s, le, display_labels,
                       model_dir / "test", "subgraph_sampled")

        # Test — full trajectories
        evaluate_model(model, X_test_f, y_test_f, le, display_labels,
                       model_dir / "test", "full_trajectory")

    print(f"\n  Results saved to {out_root}/")


# ---------------------------------------------------------------------------
# Aggregation across splits
# ---------------------------------------------------------------------------

DISPLAY_LABELS = ["late_endosome", "golgi", "postgolgitoendosome"]


def _load_report(path: Path) -> pd.DataFrame:
    from io import StringIO
    text = path.read_text()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    rep = pd.read_csv(StringIO("\n".join(lines)), index_col=0)
    acc_rows = [ln for ln in lines if ln.startswith("accuracy")]
    if acc_rows:
        rep.loc["accuracy", "f1-score"] = float(acc_rows[0].split(",")[1])
    return rep


def aggregate_results(out_dir: Path = Path("runs/classical_analysis")) -> None:
    """Sum per-split CMs across all completed splits and regenerate summary files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_root = Path("runs")

    for model_name in ("rf", "svm"):
        cm_total = None
        reports: dict[str, list] = {}  # tag → list of per-split DataFrames
        for tag in ("full_trajectory", "subgraph_sampled"):
            reports[tag] = []

        for n in range(1, len(SPLITS) + 1):
            split_dir = runs_root / f"classical_split_{n}" / model_name / "test"
            for tag in ("full_trajectory", "subgraph_sampled"):
                cm_path = split_dir / f"{tag}_confusion_matrix.csv"
                rep_path = split_dir / f"{tag}_classification_report.csv"
                if not cm_path.exists():
                    continue
                cm = pd.read_csv(cm_path, index_col=0)
                cm = cm.loc[DISPLAY_LABELS, DISPLAY_LABELS]
                if cm_total is None and tag == "full_trajectory":
                    cm_total = cm.copy() * 0
                if tag == "full_trajectory":
                    cm_total = cm_total.add(cm, fill_value=0)
                if rep_path.exists():
                    reports[tag].append(_load_report(rep_path))

        if cm_total is None:
            continue
        cm_total = cm_total.astype(int)
        fname = f"{model_name}_aggregated_cm_full"
        model_title = {"rf": "Random Forest", "svm": "SVM (tuned)"}[model_name]
        cm_total.to_csv(out_dir / f"{fname}.csv")
        fig = plot_confusion_matrix(cm_total, DISPLAY_LABELS)
        fig.suptitle(f"{model_title} — aggregated across {len(SPLITS)} CV splits", y=1.02)
        fig.savefig(out_dir / f"{fname}.png", bbox_inches="tight", dpi=150)
        plt.close(fig)

    def _balanced_acc_from_cm(cm_df: pd.DataFrame) -> float:
        arr = cm_df.values.astype(float)
        row_sums = arr.sum(axis=1)
        recalls = np.divide(np.diag(arr), row_sums, where=row_sums > 0, out=np.zeros_like(np.diag(arr), dtype=float))
        return float(recalls.mean())

    # summary_table: mean ± std across splits for each model × test set
    rows = []
    model_display = {"rf": "Random Forest", "svm": "SVM (tuned)"}
    tag_display = {"full_trajectory": "full trajectory", "subgraph_sampled": "subgraph sampled"}
    for model_name in ("rf", "svm"):
        for tag in ("full_trajectory", "subgraph_sampled"):
            accs, bal_accs, f1w, f1m = [], [], [], []
            for n in range(1, len(SPLITS) + 1):
                cm_path = (runs_root / f"classical_split_{n}" / model_name
                           / "test" / f"{tag}_confusion_matrix.csv")
                rep_path = cm_path.with_name(f"{tag}_classification_report.csv")
                if not cm_path.exists():
                    continue
                cm = pd.read_csv(cm_path, index_col=0).loc[DISPLAY_LABELS, DISPLAY_LABELS]
                bal_accs.append(_balanced_acc_from_cm(cm))
                if rep_path.exists():
                    rep = _load_report(rep_path)
                    if "accuracy" in rep.index and not pd.isna(rep.loc["accuracy", "f1-score"]):
                        accs.append(float(rep.loc["accuracy", "f1-score"]))
                    if "weighted avg" in rep.index:
                        f1w.append(float(rep.loc["weighted avg", "f1-score"]))
                    if "macro avg" in rep.index:
                        f1m.append(float(rep.loc["macro avg", "f1-score"]))
            if not bal_accs:
                continue
            def _fmt(vals):
                return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"
            rows.append({
                "Model": model_display[model_name],
                "Test set": tag_display[tag],
                "Accuracy": _fmt(accs),
                "Balanced accuracy": _fmt(bal_accs),
                "F1 weighted": _fmt(f1w),
                "F1 macro": _fmt(f1m),
            })

    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "summary_table.csv", index=False)

    print(f"  Aggregated results saved to {out_dir}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--from-split", type=int, default=1, metavar="N",
        help=f"resume from split N (1–{len(SPLITS)}); earlier splits are skipped (default: 1)",
    )
    args = parser.parse_args()

    print("Loading data …")
    data, _ = TracksDataFrame.load_npz(VIDEO_PATH)
    data.frame_rate = FRAME_RATE

    plot_feature_analysis(data, Path("runs/classical_analysis"))

    for i, split in enumerate(SPLITS):
        n = i + 1
        if n < args.from_split:
            continue
        run_split(i, split, data)

    print("\nAggregating results across splits …")
    aggregate_results()

    print(f"\n{'='*60}")
    print(f"All {len(SPLITS)} splits complete.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
