"""Train CNN and CNN-embed GNN models across all cross-validation splits.

Training order per split:
  1. CNN (crop mode, no val, 40 epochs, ES on train_loss / patience=20)
  2. CNN-embed GNN — position features (no val, no ES, 40 epochs)
  3. CNN-embed GNN — velocity features (no val, no ES, 40 epochs)

Config files are saved to configs/splits/ for easy inspection and
reproducibility of individual runs.  Progress and checkpoint paths are
written to training_all_splits.log.

Usage
-----
    # Full run (all splits, all models)
    python scripts/train_all_splits.py

    # All splits, but only graph and e2e models (CNN/CNN-embed already done)
    python scripts/train_all_splits.py --from-model graph_position

    # Resume from split 3 onwards, running all models
    python scripts/train_all_splits.py --from-split 3

    # Resume from split 3, starting from CNN-embed position (CNN already done for split 3+)
    python scripts/train_all_splits.py --from-split 3 --from-model embed_position

    # Only splits 1–4, all models
    python scripts/train_all_splits.py --to-split 4
"""
import argparse
import subprocess
import sys
import torch
import yaml
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Splits  (set IDs from video_crops_20.npz)
# ---------------------------------------------------------------------------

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
    {  # 7 — each class has both small and large recordings
        "late_endosome":       [8, 11, 14],
        "golgi":               [19, 23],
        "postgolgitoendosome": [28, 31],
    },
    {  # 8 — wide spread of track lengths (short/dense/long)
        "late_endosome":       [1, 10, 15],
        "golgi":               [18, 22],
        "postgolgitoendosome": [24, 32],
    },
]

VIDEO_PATH = "data/cytoplasmic/video_crops/video_crops_20.npz"

# Model order used for --from-model resumption
MODEL_ORDER = ["graph_position", "graph_velocity", "cnn", "embed_position", "embed_velocity", "e2e_position", "e2e_velocity", "e2e_pretrained_position", "e2e_pretrained_velocity", "cnn_trajectory"]


# ---------------------------------------------------------------------------
# Config builders
# ---------------------------------------------------------------------------

def _cnn_cfg(split_idx: int, split: dict) -> dict:
    return {
        "seed": 42,
        "output_dir": f"runs/cnn_split_{split_idx + 1}",
        "data": {
            "video_path": VIDEO_PATH,
            "frame_rate": 10,
            "mode": "crop",
            "min_length": 5,
            "max_crops_per_traj": 30,
            "test_tracks": split,
            "val_size": 0.0,
        },
        "model": {
            "channels": [16, 32],
            "embed_dim": 128,
            "dropout": 0.3,
        },
        "training": {
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "batch_size": 32,
            "num_epochs": 40,
            "weighted_loss": True,
            "early_stopping": {
                "monitor": "train_loss",
                "patience": 20,
                "min_delta": 1e-4,
            },
            "best_model": "last",
        },
    }


def _cnn_trajectory_cfg(split_idx: int, split: dict) -> dict:
    """CNN trained on full trajectories (CropSequenceCNN + trajectory-level pooling).

    Each training sample is a complete trajectory — all its crops are passed
    through the CNN backbone and pooled to produce a single trajectory-level
    prediction.  This directly optimises the trajectory classification objective
    rather than per-crop accuracy, so majority voting at inference is not needed.

    To run all 8 splits:
        python scripts/train_all_splits.py --from-model cnn_trajectory
    """
    return {
        "seed": 42,
        "output_dir": f"runs/cnn_trajectory_split_{split_idx + 1}",
        "data": {
            "video_path": VIDEO_PATH,
            "frame_rate": 10,
            "mode": "trajectory",
            "min_length": 5,
            "test_tracks": split,
            "val_size": 0.0,
        },
        "model": {
            "channels": [16, 32, 64],
            "embed_dim": 128,
            "dropout": 0.3,
        },
        "training": {
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "batch_size": 16,
            "num_epochs": 40,
            "weighted_loss": True,
            "early_stopping": {
                "monitor": "train_loss",
                "patience": 20,
                "min_delta": 1e-4,
            },
            "best_model": "last",
        },
    }


def _graph_cfg(split_idx: int, split: dict, node_features: str) -> dict:
    return {
        "seed": 42,
        "output_dir": f"runs/graph_{node_features}_split_{split_idx + 1}",
        "data": {
            "video_path": VIDEO_PATH,
            "frame_rate": 10,
            "mode": "graph",
            "test_tracks": split,
            "val_size": 0.0,
        },
        "graph": {
            "node_features": node_features,
            "max_frame_gap": 3,
            "Dt_range": [30, 120],
        },
        "model": {
            "encoder_dimension": 96,
            "num_blocks": 4,
            "num_classes": 3,
        },
        "training": {
            "lr": 1e-4,
            "weight_decay": 5e-4,
            "batch_size": 16,
            "val_batch_size": 256,
            "num_epochs": 40,
            "sample_balanced": True,
            "weighted_loss": False,
            "dataset_size_multiplier": 3,
            "early_stopping": {"monitor": None},
            "best_model": "last",
        },
    }


def _e2e_cfg(split_idx: int, split: dict) -> dict:
    return {
        "seed": 42,
        "output_dir": f"runs/e2e_velocity_split_{split_idx + 1}",
        "data": {
            "video_path": VIDEO_PATH,
            "frame_rate": 10,
            "mode": "video",
            "test_tracks": split,
            "val_size": 0.0,
        },
        "graph": {
            "node_features": "velocity",
            "max_frame_gap": 3,
            "Dt_range": [30, 120],
        },
        "model": {
            "encoder_dimension": 96,
            "num_blocks": 4,
            "num_classes": 3,
            "cnn": {
                "channels": [16, 32],
                "kernel_size": 3,
                "fusion": "add",
            },
        },
        "training": {
            "lr": 1e-4,
            "weight_decay": 5e-4,
            "batch_size": 16,
            "val_batch_size": 256,
            "num_epochs": 40,
            "sample_balanced": True,
            "weighted_loss": False,
            "dataset_size_multiplier": 3,
            "early_stopping": {"monitor": None},
            "best_model": "last",
        },
    }


def _e2e_pretrained_velocity_cfg(split_idx: int, split: dict, cnn_checkpoint: Path) -> dict:
    cfg = _e2e_cfg(split_idx, split)
    cfg["output_dir"] = f"runs/e2e_pretrained_split_{split_idx + 1}"
    cfg["model"]["cnn"]["pretrained_checkpoint"] = str(cnn_checkpoint)
    return cfg


def _e2e_pretrained_position_cfg(split_idx: int, split: dict, cnn_checkpoint: Path) -> dict:
    cfg = _e2e_position_cfg(split_idx, split)
    cfg["output_dir"] = f"runs/e2e_pretrained_position_split_{split_idx + 1}"
    cfg["model"]["cnn"]["pretrained_checkpoint"] = str(cnn_checkpoint)
    return cfg


def _e2e_position_cfg(split_idx: int, split: dict) -> dict:
    cfg = _e2e_cfg(split_idx, split)
    cfg["output_dir"] = f"runs/e2e_position_split_{split_idx + 1}"
    cfg["graph"]["node_features"] = "position"
    return cfg


def _gnn_cfg(split_idx: int, split: dict, node_features: str, cnn_checkpoint: Path) -> dict:
    return {
        "seed": 42,
        "output_dir": f"runs/cnn_embed_{node_features}_split_{split_idx + 1}",
        "data": {
            "frame_rate": 10,
            "mode": "cnn_embed",
            "video_path": VIDEO_PATH,
            "test_tracks": split,
            "val_size": 0.0,
        },
        "graph": {
            "node_features": node_features,
            "max_frame_gap": 3,
            "Dt_range": [30, 120],
            "cnn_embed": {
                "checkpoint": str(cnn_checkpoint),
            },
        },
        "model": {
            "encoder_dimension": 96,
            "num_blocks": 4,
            "num_classes": 3,
        },
        "training": {
            "lr": 1e-4,
            "weight_decay": 5e-4,
            "batch_size": 16,
            "val_batch_size": 256,
            "num_epochs": 40,
            "sample_balanced": True,
            "weighted_loss": False,
            "dataset_size_multiplier": 3,
            "early_stopping": {
                "monitor": None,
            },
            "best_model": "last",
        },
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _ListDumper(yaml.Dumper):
    pass


_ListDumper.add_representer(
    list,
    lambda d, data: d.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True),
)


def _save_cfg(cfg: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(cfg, f, Dumper=_ListDumper, default_flow_style=False, sort_keys=False)


def _run(script: str, config_path: Path) -> None:
    cmd = [sys.executable, script, "--config", str(config_path)]
    print(f"\n  $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _find_last_ckpt(output_dir: str) -> Path:
    matches = sorted(
        Path(output_dir).rglob("last.ckpt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not matches:
        raise FileNotFoundError(f"No last.ckpt found under {output_dir!r}")
    return matches[0]


def _log(msg: str, log_file) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    log_file.write(line + "\n")
    log_file.flush()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--from-split", type=int, default=1, metavar="N",
        help=f"resume from split N (1-{len(SPLITS)}); earlier splits are skipped (default: 1)",
    )
    parser.add_argument(
        "--to-split", type=int, default=len(SPLITS), metavar="N",
        help=f"stop after split N, inclusive (1-{len(SPLITS)}); default: {len(SPLITS)}",
    )
    parser.add_argument(
        "--from-model", choices=MODEL_ORDER, default="cnn",
        help="skip all models before this one, applied to every split in the range (default: cnn)",
    )
    parser.add_argument(
        "--to-model", choices=MODEL_ORDER, default=MODEL_ORDER[-1],
        help="stop after this model, inclusive (default: last model)",
    )
    args = parser.parse_args()

    print(f"CUDA available: {torch.cuda.is_available()}")

    from_model_idx = MODEL_ORDER.index(args.from_model)
    to_model_idx   = MODEL_ORDER.index(args.to_model)

    def _skip(model_name: str) -> bool:
        idx = MODEL_ORDER.index(model_name)
        return idx < from_model_idx or idx > to_model_idx

    configs_dir = Path("configs/splits")
    configs_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path("training_all_splits.log")

    with open(log_path, "a") as log:
        _log(f"{'='*60}", log)
        _log(
            f"Starting: splits {args.from_split}–{args.to_split}, "
            f"models '{args.from_model}'–'{args.to_model}'",
            log,
        )
        _log(f"{'='*60}", log)

        for i, split in enumerate(SPLITS):
            n = i + 1
            if n < args.from_split:
                continue
            if n > args.to_split:
                break

            _log(f"\n{'─'*60}", log)
            _log(f"Split {n}/{len(SPLITS)}", log)
            _log(f"{'─'*60}", log)

            total = len(SPLITS)
            cnn_output_dir = f"runs/cnn_split_{n}"
            cnn_cfg_path = configs_dir / f"cnn_split_{n}.yaml"

            # ── CNN ──────────────────────────────────────────────────────────
            need_cnn_ckpt = (
                not _skip("embed_position") or not _skip("embed_velocity")
                or not _skip("e2e_pretrained_velocity") or not _skip("e2e_pretrained_position")
            )
            if not _skip("cnn"):
                _save_cfg(_cnn_cfg(i, split), cnn_cfg_path)
                _log(f"[{n}/{total}] CNN training — {cnn_cfg_path}", log)
                _run("scripts/train_cnn.py", cnn_cfg_path)
                cnn_ckpt = _find_last_ckpt(cnn_output_dir)
                _log(f"[{n}/{total}] CNN done. Checkpoint: {cnn_ckpt}", log)
            elif need_cnn_ckpt:
                cnn_ckpt = _find_last_ckpt(cnn_output_dir)
                _log(f"[{n}/{total}] CNN skipped. Using existing checkpoint: {cnn_ckpt}", log)
            else:
                cnn_ckpt = None

            # ── CNN-embed GNN ─────────────────────────────────────────────────
            for model_key, node_features in [("embed_position", "position"), ("embed_velocity", "velocity")]:
                if _skip(model_key):
                    continue
                gnn_cfg_path = configs_dir / f"cnn_embed_{node_features}_split_{n}.yaml"
                _save_cfg(_gnn_cfg(i, split, node_features, cnn_ckpt), gnn_cfg_path)
                _log(f"[{n}/{total}] CNN-embed ({node_features}) — {gnn_cfg_path}", log)
                _run("scripts/train.py", gnn_cfg_path)
                _log(f"[{n}/{total}] CNN-embed ({node_features}) done.", log)

            # ── Pure graph GNN ────────────────────────────────────────────────
            for node_features in ["position", "velocity"]:
                if _skip(f"graph_{node_features}"):
                    continue
                graph_cfg_path = configs_dir / f"graph_{node_features}_split_{n}.yaml"
                _save_cfg(_graph_cfg(i, split, node_features), graph_cfg_path)
                _log(f"[{n}/{total}] Graph ({node_features}) — {graph_cfg_path}", log)
                _run("scripts/train.py", graph_cfg_path)
                _log(f"[{n}/{total}] Graph ({node_features}) done.", log)

            # ── End-to-end CNN+graph velocity (from scratch) ─────────────────
            if not _skip("e2e_velocity"):
                e2e_vel_cfg_path = configs_dir / f"e2e_velocity_split_{n}.yaml"
                _save_cfg(_e2e_cfg(i, split), e2e_vel_cfg_path)
                _log(f"[{n}/{total}] End-to-end (velocity) — {e2e_vel_cfg_path}", log)
                _run("scripts/train.py", e2e_vel_cfg_path)
                _log(f"[{n}/{total}] End-to-end (velocity) done.", log)

            # ── End-to-end CNN+graph position (from scratch) ──────────────────
            if not _skip("e2e_position"):
                e2e_pos_cfg_path = configs_dir / f"e2e_position_split_{n}.yaml"
                _save_cfg(_e2e_position_cfg(i, split), e2e_pos_cfg_path)
                _log(f"[{n}/{total}] End-to-end (position) — {e2e_pos_cfg_path}", log)
                _run("scripts/train.py", e2e_pos_cfg_path)
                _log(f"[{n}/{total}] End-to-end (position) done.", log)

            # ── End-to-end CNN+graph (pretrained CNN backbone, velocity) ─────
            if not _skip("e2e_pretrained_velocity"):
                e2e_pre_vel_cfg_path = configs_dir / f"e2e_pretrained_velocity_split_{n}.yaml"
                _save_cfg(_e2e_pretrained_velocity_cfg(i, split, cnn_ckpt), e2e_pre_vel_cfg_path)
                _log(f"[{n}/{total}] End-to-end (pretrained CNN, velocity) — {e2e_pre_vel_cfg_path}", log)
                _run("scripts/train.py", e2e_pre_vel_cfg_path)
                _log(f"[{n}/{total}] End-to-end (pretrained CNN, velocity) done.", log)

            # ── End-to-end CNN+graph (pretrained CNN backbone, position) ─────
            if not _skip("e2e_pretrained_position"):
                e2e_pre_pos_cfg_path = configs_dir / f"e2e_pretrained_position_split_{n}.yaml"
                _save_cfg(_e2e_pretrained_position_cfg(i, split, cnn_ckpt), e2e_pre_pos_cfg_path)
                _log(f"[{n}/{total}] End-to-end (pretrained CNN, position) — {e2e_pre_pos_cfg_path}", log)
                _run("scripts/train.py", e2e_pre_pos_cfg_path)
                _log(f"[{n}/{total}] End-to-end (pretrained CNN, position) done.", log)

            # ── Trajectory-level CNN ──────────────────────────────────────────
            if not _skip("cnn_trajectory"):
                cnn_traj_cfg_path = configs_dir / f"cnn_trajectory_split_{n}.yaml"
                _save_cfg(_cnn_trajectory_cfg(i, split), cnn_traj_cfg_path)
                _log(f"[{n}/{total}] CNN (trajectory) — {cnn_traj_cfg_path}", log)
                _run("scripts/train_cnn.py", cnn_traj_cfg_path)
                _log(f"[{n}/{total}] CNN (trajectory) done.", log)

        _log(f"\n{'='*60}", log)
        _log(f"All {len(SPLITS)} × {len(MODEL_ORDER)} = {len(SPLITS) * len(MODEL_ORDER)} training runs complete.", log)
        _log(f"{'='*60}", log)


if __name__ == "__main__":
    main()
