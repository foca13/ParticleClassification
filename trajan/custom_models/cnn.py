from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import yaml


def _cnn_backbone(channels: tuple, in_c: int = 1, kernel_size: int = 3) -> Tuple[nn.Sequential, int]:
    """Build the shared Conv→BN→ReLU→Conv→BN→ReLU→MaxPool backbone."""
    p = kernel_size // 2
    blocks = []
    for out_c in channels:
        blocks += [
            nn.Conv2d(in_c, out_c, kernel_size=kernel_size, padding=p),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c * 2, kernel_size=kernel_size, padding=p),
            nn.BatchNorm2d(out_c * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        ]
        in_c = out_c * 2
    return nn.Sequential(*blocks), in_c


class SingleCropCNN(nn.Module):
    """2D CNN classifier for single-channel image crops.

    Each training sample is one crop. No temporal pooling is applied.

    Parameters
    ----------
    channels : tuple of int
        Output channels per conv block (same convention as CropSequenceCNN).
    embed_dim : int
        Projection dimension after spatial pooling.
    num_classes : int
        Number of output classes.
    dropout : float
        Dropout probability.

    Inputs
    ------
    imgs : Tensor of shape ``(N, 1, H, W)``

    Returns
    -------
    Tensor of shape ``(N, num_classes)``
    """

    def __init__(
        self,
        channels: tuple = (16, 32, 64),
        embed_dim: int = 128,
        num_classes: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone, feat_dim = _cnn_backbone(channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes),
        )

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        x = self.backbone(imgs)  # (N, C, h, w)
        x = self.pool(x)         # (N, C, 1, 1)
        return self.head(x)      # (N, num_classes)

    def embed(self, imgs: torch.Tensor) -> torch.Tensor:
        """Return the pre-classifier embedding for each image.

        Runs through backbone → pool → all head layers except the final
        Linear, giving a ``(N, embed_dim // 2)`` feature vector per image.
        Call with ``model.eval()`` to disable Dropout.
        """
        x = self.backbone(imgs)  # (N, C, h, w)
        x = self.pool(x)         # (N, C, 1, 1)
        for layer in list(self.head.children())[:-1]:
            x = layer(x)
        return x  # (N, embed_dim // 2)


class CropSequenceCNN(nn.Module):
    """2D CNN classifier for variable-length sequences of single-channel image crops.

    Each trajectory is represented as a sequence of T single-channel crops.
    Spatial features are extracted per frame with Conv2d blocks, then averaged
    over the temporal dimension to produce a fixed-size trajectory embedding.

    Parameters
    ----------
    channels : tuple of int
        First-conv output channels per block. Each block consists of
        Conv(in→ch) → Conv(ch→ch×2) → MaxPool2d(2), so the block's output
        depth is ``ch×2`` and the next block's input is ``ch×2``.
        The final backbone output has ``channels[-1]×2`` channels.
    embed_dim : int
        Dimension of the per-trajectory embedding after temporal pooling.
    num_classes : int
        Number of output classes.
    dropout : float
        Dropout probability applied after the projection and in the head.

    Inputs
    ------
    imgs : Tensor of shape ``(N, 1, H, W)``
        All frames from all trajectories in the batch, concatenated.
    batch_idx : LongTensor of shape ``(N,)``
        Index of the trajectory that each frame belongs to (0-based,
        contiguous from 0 to B-1).

    Returns
    -------
    Tensor of shape ``(B, num_classes)``
        Class logits, one row per trajectory.
    """

    def __init__(
        self,
        channels: tuple = (16, 32, 64),
        embed_dim: int = 128,
        num_classes: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.backbone, feat_dim = _cnn_backbone(channels)
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)

        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes),
        )

    def forward(self, imgs: torch.Tensor, batch_idx: torch.Tensor) -> torch.Tensor:
        # Per-frame spatial features: (N, 1, H, W) -> (N, embed_dim)
        x = self.backbone(imgs)        # (N, C, h, w)
        x = self.spatial_pool(x)       # (N, C, 1, 1)
        x = self.proj(x)               # (N, embed_dim)

        # Temporal mean pooling: (N, embed_dim) -> (B, embed_dim)
        B = int(batch_idx.max().item()) + 1
        embed_dim = x.size(1)
        pooled = torch.zeros(B, embed_dim, device=x.device, dtype=x.dtype)
        counts = torch.zeros(B, 1, device=x.device, dtype=x.dtype)
        idx_exp = batch_idx.unsqueeze(1).expand(-1, embed_dim)
        pooled.scatter_add_(0, idx_exp, x)
        counts.scatter_add_(0, batch_idx.unsqueeze(1), torch.ones(len(batch_idx), 1, device=x.device, dtype=x.dtype))
        pooled = pooled / counts.clamp(min=1)

        return self.head(pooled)


def load_single_crop_cnn_from_checkpoint(checkpoint: str) -> SingleCropCNN:
    """Load a trained SingleCropCNN from a CropCNNClassifier Lightning checkpoint.

    The model architecture is read from ``config.yaml`` saved alongside the
    checkpoint file. The number of output classes is inferred from the
    checkpoint weights, so no extra arguments are required.

    Parameters
    ----------
    checkpoint : str or Path
        Path to the ``.ckpt`` file produced by ``scripts/train_cnn.py``.

    Returns
    -------
    SingleCropCNN
        Model in eval mode with trained weights loaded.
    """
    checkpoint = Path(checkpoint)
    ckpt = torch.load(str(checkpoint), map_location="cpu")

    cfg_path = checkpoint.parent / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    cnn_cfg = cfg.get("model", {})
    num_classes = ckpt["state_dict"]["model.head.7.weight"].shape[0]

    model = SingleCropCNN(
        channels=tuple(cnn_cfg.get("channels", [16, 32])),
        embed_dim=cnn_cfg.get("embed_dim", 128),
        num_classes=num_classes,
        dropout=cnn_cfg.get("dropout", 0.3),
    )

    state = {
        k[len("model."):]: v
        for k, v in ckpt["state_dict"].items()
        if k.startswith("model.")
    }
    model.load_state_dict(state)
    model.eval()
    return model
