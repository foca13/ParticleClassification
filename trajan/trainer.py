from datetime import datetime
from pathlib import Path

import numpy as np
import deeplay as dl
import lightning as L
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import yaml
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from torchvision.transforms import Compose

from trajan.custom_models.classifier import VideoGraphClassifier
from trajan.custom_models.cnn import load_single_crop_cnn_from_checkpoint
from trajan.custom_models.late_fusion import LateFusionMPM
from trajan.custom_models.magik import MagikMPM, ImageGraphConv
from trajan.data import TracksDataFrame
from trajan.dataset import VelocityGraphDataset, PositionGraphDataset, CnnEmbedGraphDataset
from trajan.evaluation import GraphEpochEvalCallback, evaluate, _save_eval, evaluate_full_trajectories
from trajan.graph import VelocityGraphFromTrajectories, PositionGraphFromTrajectories
from trajan.transforms import RandomFlip, RandomRotation
from trajan.visualization import plot_training_curves


def _collate_video(batch):
    graphs, imgs_list = zip(*batch)
    return Batch.from_data_list(list(graphs)), torch.cat(imgs_list, dim=0)


def check_val_coverage(dataset, num_classes: int, display_labels: list) -> None:
    """Raise ValueError if any class has no validation trajectories."""
    present = {int(g.graph_label.item()) for g in dataset.graph_dataset}
    missing = set(range(num_classes)) - present
    if missing:
        missing_names = [display_labels[i] for i in sorted(missing)]
        raise ValueError(
            f"Validation set has no trajectories for "
            f"class(es): {missing_names}. Use a different split or reduce Dt_range."
        )


def print_split_summary(train_data, val_data=None, test_data=None) -> None:
    """Print a compact per-class summary of the train(/val)(/test) split."""
    train_desc = train_data.describe_tracks(print_msg=False)
    val_desc = val_data.describe_tracks(print_msg=False) if val_data is not None else {}
    test_desc = test_data.describe_tracks(print_msg=False) if test_data is not None else {}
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


def build_run_name(cfg: dict) -> str:
    g = cfg["graph"]
    return f"Dt_min{g['Dt_range'][0]}_Dt_max{g['Dt_range'][1]}"


def build_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def run(cfg: dict, trial=None, resume_from: str | None = None):
    """Train a model from a config dictionary.

    Parameters
    ----------
    cfg : dict
        Parsed YAML config dictionary.
    trial : optuna.Trial, optional
        If provided, enables Optuna pruning via a Lightning callback.

    Returns
    -------
    tuple[float, Path, dl.CategoricalClassifier, list[str]]
        best_val_loss, run_dir, best_model, display_labels.
    """
    L.seed_everything(cfg["seed"])

    device = "gpu" if torch.cuda.is_available() else "cpu"
    print(f"CUDA available: {torch.cuda.is_available()} — using accelerator='{device}'")

    run_name = build_run_name(cfg)
    run_id = build_run_id()

    run_dir = Path(cfg["output_dir"]) / run_name / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = CSVLogger(
        save_dir=cfg["output_dir"],
        name=run_name,
        version=run_id,
    )

    # -------------------------------------------------------------------------
    # Data
    # -------------------------------------------------------------------------
    frame_rate = cfg["data"]["frame_rate"]
    training_mode = cfg["data"].get("mode", "graph")

    if training_mode in ("video", "cnn_embed", "late_fusion"):
        data, crops = TracksDataFrame.load_npz(cfg["data"]["video_path"])
        data.frame_rate = frame_rate
    elif cfg["data"].get("video_path"):
        data, _ = TracksDataFrame.load_npz(cfg["data"]["video_path"])
        data.frame_rate = frame_rate
        crops = None
    else:
        data = pd.read_csv(cfg["data"]["path"], skiprows=1)
        data = TracksDataFrame(data, frame_rate=frame_rate)
        crops = None

    data_description = data.describe_tracks()
    display_labels = data_description["particle_types"]
    cfg["data"]["label_order"] = list(display_labels)

    test_tracks_cfg = cfg["data"].get("test_tracks")
    if test_tracks_cfg is not None:
        remaining_data, test_data = data.split_train_test_manual(test_tracks_cfg)
    else:
        remaining_data, test_data = data, None

    val_tracks = cfg["data"].get("val_tracks")
    val_size = cfg["data"].get("val_size", cfg["data"].get("test_size", 0.25))
    if val_tracks is not None:
        train_data, val_data = remaining_data.split_train_test_manual(val_tracks)
    elif val_size:
        train_data, val_data = remaining_data.split_train_test(
            test_size=float(val_size), seed=cfg["seed"]
        )
        cfg["data"]["val_tracks"] = "random_split"
    else:
        train_data, val_data = remaining_data, None

    print_split_summary(train_data, val_data, test_data)

    class _InlineListDumper(yaml.Dumper):
        pass
    _InlineListDumper.add_representer(
        list,
        lambda dumper, data: dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True),
    )
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, Dumper=_InlineListDumper, default_flow_style=False, sort_keys=False)

    # -------------------------------------------------------------------------
    # Graphs
    # -------------------------------------------------------------------------
    Dt_range = cfg["graph"]["Dt_range"]
    max_frame_gap = cfg["graph"]["max_frame_gap"]
    node_features = cfg["graph"].get("node_features", "velocity")

    velocity_std = 1.0
    if node_features == "position":
        graph_builder = PositionGraphFromTrajectories.from_tracks(
            train_data, max_frame_gap
        )
        cfg["graph"]["connectivity_radius"] = float(graph_builder.connectivity_radius)
    else:
        graph_builder, velocity_std = VelocityGraphFromTrajectories.from_tracks(
            train_data, max_frame_gap, frame_rate=frame_rate
        )
        cfg["graph"]["velocity_std"] = float(velocity_std)
        cfg["graph"]["max_velocity_diff"] = float(graph_builder.max_velocity_diff)

    train_graphs = graph_builder(train_data, target_column="type", split_tracks=True, label_order=display_labels)
    val_graphs = graph_builder(val_data, target_column="type", split_tracks=True, label_order=display_labels) if val_data is not None else []

    # -------------------------------------------------------------------------
    # Datasets
    # -------------------------------------------------------------------------
    _rot, _flip = RandomRotation(), RandomFlip()
    if training_mode in ("video", "late_fusion"):
        def transform(graph, imgs=None):
            graph, imgs = _rot(graph, imgs)
            graph, imgs = _flip(graph, imgs)
            return graph, imgs
    else:
        transform = Compose([_rot, _flip])

    dm = cfg["training"]["dataset_size_multiplier"]
    train_dataset_size = int(dm * sum(len(g.x) for g in train_graphs) / np.mean(Dt_range))
    val_dataset_size = 5 * int(sum(len(g.x) for g in val_graphs) / np.mean(Dt_range)) if val_graphs else 0

    cnn_ckpt = None
    if training_mode == "cnn_embed":
        cnn_ckpt = cfg["graph"]["cnn_embed"]["checkpoint"]
        train_dataset = CnnEmbedGraphDataset(
            train_graphs, Dt_range, train_dataset_size,
            transform=transform, target="global",
            sample_balanced=cfg["training"]["sample_balanced"],
            crops=crops,
            checkpoint=cnn_ckpt,
            node_features=node_features,
            velocity_std=velocity_std,
        )
        val_dataset = CnnEmbedGraphDataset(
            val_graphs, Dt_range, val_dataset_size,
            target="global",
            crops=crops,
            checkpoint=cnn_ckpt,
            node_features=node_features,
            velocity_std=velocity_std,
        ) if val_graphs else None
    else:
        crops_arg = crops if training_mode in ("video", "late_fusion") else None

        if node_features == "position":
            train_dataset = PositionGraphDataset(
                train_graphs, Dt_range, train_dataset_size,
                transform=transform, target="global",
                sample_balanced=cfg["training"]["sample_balanced"],
                crops=crops_arg,
            )
            val_dataset = PositionGraphDataset(
                val_graphs, Dt_range, val_dataset_size,
                target="global", crops=crops_arg,
            ) if val_graphs else None
        else:
            train_dataset = VelocityGraphDataset(
                train_graphs, Dt_range, train_dataset_size,
                velocity_std=velocity_std, transform=transform,
                target="global", sample_balanced=cfg["training"]["sample_balanced"],
                crops=crops_arg,
            )
            val_dataset = VelocityGraphDataset(
                val_graphs, Dt_range, val_dataset_size,
                velocity_std=velocity_std, target="global", crops=crops_arg,
            ) if val_graphs else None

    if val_dataset is not None:
        check_val_coverage(val_dataset, cfg["model"]["num_classes"], display_labels)

    if test_data is not None:
        test_graphs = graph_builder(test_data, target_column="type", split_tracks=True, label_order=display_labels)
        test_dataset_size = 5 * int(sum(len(g.x) for g in test_graphs) / np.mean(Dt_range)) if test_graphs else 1
        if training_mode == "cnn_embed":
            test_dataset = CnnEmbedGraphDataset(
                test_graphs, Dt_range, test_dataset_size,
                target="global", crops=crops, checkpoint=cnn_ckpt,
                node_features=node_features, velocity_std=velocity_std,
            )
        elif node_features == "position":
            test_dataset = PositionGraphDataset(
                test_graphs, Dt_range, test_dataset_size,
                target="global", crops=crops_arg,
            )
        else:
            test_dataset = VelocityGraphDataset(
                test_graphs, Dt_range, test_dataset_size,
                velocity_std=velocity_std, target="global", crops=crops_arg,
            )
    else:
        test_dataset = None

    example_graph = train_dataset[0]
    if training_mode in ("video", "late_fusion"):
        example_graph = example_graph[0]
    num_extra_features = example_graph.graph_features.shape[-1]

    if training_mode in ("video", "late_fusion"):
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=cfg["training"]["batch_size"],
            shuffle=True, collate_fn=_collate_video,
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=cfg["training"]["val_batch_size"],
            collate_fn=_collate_video,
        ) if val_dataset is not None else None
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=cfg["training"]["batch_size"],
            shuffle=True, num_workers=0,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=cfg["training"]["val_batch_size"],
            num_workers=0,
        ) if val_dataset is not None else None

    if test_dataset is not None:
        if training_mode in ("video", "late_fusion"):
            test_loader = torch.utils.data.DataLoader(
                test_dataset, batch_size=cfg["training"]["val_batch_size"],
                collate_fn=_collate_video,
            )
        else:
            test_loader = DataLoader(
                test_dataset, batch_size=cfg["training"]["val_batch_size"],
                num_workers=0,
            )
    else:
        test_loader = None

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    num_classes = cfg["model"]["num_classes"]
    encoder_dimension = cfg["model"]["encoder_dimension"]
    num_blocks = cfg["model"]["num_blocks"]

    _lr = float(cfg["training"]["lr"])
    _wd = float(cfg["training"]["weight_decay"])

    if training_mode == "video":
        cnn_cfg = cfg["model"].get("cnn", {})
        inner_model = ImageGraphConv(
            [encoder_dimension] * num_blocks,
            out_features=num_classes,
            out_activation=nn.Softmax(dim=1),
            cnn_channels=cnn_cfg.get("channels", [8, 16, 32]),
            kernel_size=cnn_cfg.get("kernel_size", 3),
            fusion=cnn_cfg.get("fusion", "add"),
        )
        inner_model.head.configure(in_features=encoder_dimension + num_extra_features, out_features=num_classes)
        inner_model = inner_model.create()

        pretrained_ckpt = cnn_cfg.get("pretrained_checkpoint")
        if pretrained_ckpt:
            pretrained_cnn = load_single_crop_cnn_from_checkpoint(pretrained_ckpt)
            inner_model.convs.load_state_dict(pretrained_cnn.backbone.state_dict())
            print(f"  Loaded pretrained CNN backbone from: {pretrained_ckpt}")

        loss_fn = nn.CrossEntropyLoss()
        model = VideoGraphClassifier(
            model=inner_model,
            optimizer=dl.Adam(lr=_lr, weight_decay=_wd),
            loss=loss_fn,
            num_classes=num_classes,
        ).build()
    elif training_mode == "late_fusion":
        cnn_cfg = cfg["model"].get("cnn", {})
        inner_model = LateFusionMPM(
            [encoder_dimension] * num_blocks,
            out_features=num_classes,
            out_activation=nn.Softmax(dim=1),
            cnn_channels=cnn_cfg.get("channels", [16, 32]),
            kernel_size=cnn_cfg.get("kernel_size", 3),
        )
        # head input: g_embed (enc_dim) + c_embed (enc_dim) + graph_features
        inner_model.head.configure(
            in_features=encoder_dimension * 2 + num_extra_features,
            out_features=num_classes,
        )
        inner_model = inner_model.create()

        pretrained_ckpt = cnn_cfg.get("pretrained_checkpoint")
        if pretrained_ckpt:
            pretrained_cnn = load_single_crop_cnn_from_checkpoint(pretrained_ckpt)
            inner_model.cnn_convs.load_state_dict(pretrained_cnn.backbone.state_dict())
            print(f"  Loaded pretrained CNN backbone from: {pretrained_ckpt}")

        loss_fn = nn.CrossEntropyLoss()
        model = VideoGraphClassifier(
            model=inner_model,
            optimizer=dl.Adam(lr=_lr, weight_decay=_wd),
            loss=loss_fn,
            num_classes=num_classes,
        ).build()
    else:
        inner_model = MagikMPM(
            [encoder_dimension] * num_blocks,
            out_features=num_classes,
            out_activation=nn.Softmax(dim=1),
        )
        inner_model.head.configure(in_features=encoder_dimension + num_extra_features, out_features=num_classes)

        if cfg["training"].get("weighted_loss", False):
            labels_arr = np.array([g.graph_label.item() for g in train_graphs])
            counts = np.bincount(labels_arr, minlength=num_classes).astype(float)
            class_weights = torch.tensor(len(labels_arr) / (num_classes * counts), dtype=torch.float)
            loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        else:
            loss_fn = nn.CrossEntropyLoss()

        model = dl.CategoricalClassifier(
            model=inner_model,
            optimizer=dl.Adam(lr=_lr, weight_decay=_wd),
            loss=loss_fn,
            num_classes=num_classes,
        ).build()

    if "scheduler" in cfg["training"]:
        import types
        _warmup_epochs = int(cfg["training"]["scheduler"].get("warmup_epochs", 5))
        _start_factor = float(cfg["training"]["scheduler"].get("start_factor", 0.1))
        _eta_min = float(cfg["training"]["scheduler"].get("eta_min", 0))
        _num_epochs = int(cfg["training"]["num_epochs"])

        def _configure_optimizers(self):
            optimizer = torch.optim.Adam(self.parameters(), lr=_lr, weight_decay=_wd)
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=_start_factor, end_factor=1.0, total_iters=_warmup_epochs
            )
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, _num_epochs - _warmup_epochs), eta_min=_eta_min
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[_warmup_epochs]
            )
            return [optimizer], [{"scheduler": scheduler, "interval": "epoch"}]

        model.configure_optimizers = types.MethodType(_configure_optimizers, model)

    # -------------------------------------------------------------------------
    # Callbacks and logger
    # -------------------------------------------------------------------------
    es_cfg = cfg["training"].get("early_stopping") or {}
    if not es_cfg and "patience" in cfg["training"]:
        es_cfg = {
            "monitor": "val_loss" if val_dataset is not None else "train_loss",
            "patience": cfg["training"]["patience"],
            "min_delta": cfg["training"].get("min_delta", 1e-4),
        }
    es_monitor = es_cfg.get("monitor")
    best_model_cfg = cfg["training"].get("best_model", "checkpoint")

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
        callbacks.append(GraphEpochEvalCallback(test_loader, prefix="test", training_mode=training_mode))

    if trial is not None:
        from optuna.integration import PyTorchLightningPruningCallback
        monitor_for_optuna = es_monitor or "train_loss"
        callbacks.append(PyTorchLightningPruningCallback(trial, monitor=monitor_for_optuna))

    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------
    trainer = dl.Trainer(
        max_epochs=cfg["training"]["num_epochs"],
        accelerator=device,
        callbacks=callbacks,
        logger=logger,
        enable_progress_bar=trial is None,
    )
    if val_loader is not None:
        trainer.fit(model, train_loader, val_loader, ckpt_path=resume_from)
    else:
        trainer.fit(model, train_loader, ckpt_path=resume_from)

    metrics_csv = Path(trainer.logger.log_dir) / "metrics.csv"
    if metrics_csv.exists():
        plot_training_curves(metrics_csv, run_dir)

    hparams_yaml = Path(trainer.logger.log_dir) / "hparams.yaml"
    if hparams_yaml.exists():
        hparams_yaml.unlink()

    cfg["training"]["actual_epochs"] = trainer.current_epoch + 1
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, Dumper=_InlineListDumper, default_flow_style=False, sort_keys=False)

    model_cls = VideoGraphClassifier if training_mode in ("video", "late_fusion") else dl.CategoricalClassifier
    if best_model_cfg == "last":
        best_model = model
    elif checkpoint_cb.best_model_path:
        best_model = model_cls.load_from_checkpoint(checkpoint_cb.best_model_path)
    else:
        best_model = model

    best_val_loss = checkpoint_cb.best_model_score.item() if checkpoint_cb.best_model_score is not None else float("inf")

    # ── Post-training evaluation ──────────────────────────────────────────────
    _save_eval(best_model, train_loader, display_labels, training_mode,
               run_dir / "train", tag="subgraph-sampled")

    for split_name, split_loader, split_dataset in [
        ("val",  val_loader,  val_dataset),
        ("test", test_loader, test_dataset),
    ]:
        if split_dataset is None:
            continue
        split_dir = run_dir / split_name
        _save_eval(best_model, split_loader, display_labels, training_mode,
                   split_dir, tag="subgraph-sampled")
        evaluate_full_trajectories(best_model, split_dataset, display_labels,
                                   training_mode, split_dir)

    return best_val_loss, run_dir, best_model, display_labels
