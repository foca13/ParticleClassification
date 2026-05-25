from typing import Sequence, Type, Union

import torch
import torch.nn as nn
import deeplay as dl
from deeplay import GlobalMeanPool

from trajan.custom_models.cnn import _cnn_backbone


class LateFusionMPM(dl.GraphToGlobalMPM):
    """Late-fusion classifier with independent GNN and CNN branches.

    Two branches process kinematic and visual information separately and are
    only merged at the classification head:

        GNN branch: kinematic node features
                    → encoder → message-passing backbone → GlobalMeanPool
                    → g_embed  (enc_dim,)

        CNN branch: per-node crop images (1, H, W) [one crop per graph node]
                    → shared conv backbone → spatial avg pool → linear projection
                    → temporal mean pool across all nodes in each graph
                    → c_embed  (enc_dim,)

        Head input: [ g_embed | c_embed | graph_features ]
                      (enc_dim * 2 + n_graph_feat,)

    Because g_embed and c_embed occupy disjoint slices of the head-input vector,
    ∂loss/∂g_embed and ∂loss/∂c_embed are independently measurable, giving a
    direct comparison of each branch's influence on each prediction.

    Parameters
    ----------
    hidden_features : Sequence[int]
        Hidden dimensions for GNN encoder and backbone blocks.
    out_features : int
        Number of output classes.
    cnn_channels : Sequence[int]
        First-conv output channels per CNN block (same convention as
        SingleCropCNN). Default: (16, 32).
    kernel_size : int
        Kernel size for CNN conv layers. Default: 3.
    """

    def __init__(
        self,
        hidden_features: Sequence[int],
        out_features: int,
        pool: Union[Type[nn.Module], nn.Module] = GlobalMeanPool,
        out_activation: Union[Type[nn.Module], nn.Module, None] = None,
        cnn_channels: Sequence[int] = (16, 32),
        kernel_size: int = 3,
    ):
        super().__init__(hidden_features, out_features, pool, out_activation)

        self.cnn_convs, feat_dim = _cnn_backbone(cnn_channels, kernel_size=kernel_size)
        self.cnn_pool = nn.AdaptiveAvgPool2d(1)
        self.cnn_flat = nn.Flatten()
        self.cnn_proj = nn.Linear(feat_dim, hidden_features[0])

    def forward(self, data, imgs: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        data : torch_geometric.data.Batch
            Batched graph. ``data.batch`` maps each node to its graph index.
        imgs : Tensor, shape (N_nodes, 1, H, W)
            One normalised crop per node, in the same node order as ``data.x``.
        """
        # ---- GNN branch ----
        x        = self.encoder(data)
        x        = self.backbone(x)
        x        = self.selector(x)
        g_embed  = self.pool(x)                        # (B, enc_dim)

        # ---- CNN branch ----
        # Per-node: backbone → spatial pool → projection  →  (N_nodes, enc_dim)
        c_feat = self.cnn_proj(
            self.cnn_flat(self.cnn_pool(self.cnn_convs(imgs)))
        )

        # Temporal mean pool: average c_feat over nodes belonging to each graph
        B       = g_embed.shape[0]
        enc_dim = c_feat.shape[1]
        idx     = data.batch.unsqueeze(1).expand(-1, enc_dim)
        c_sum   = torch.zeros(B, enc_dim, device=c_feat.device, dtype=c_feat.dtype)
        cnt     = torch.zeros(B, 1,       device=c_feat.device, dtype=c_feat.dtype)
        c_sum.scatter_add_(0, idx, c_feat)
        cnt.scatter_add_(0, data.batch.unsqueeze(1),
                         torch.ones(len(data.batch), 1,
                                    device=c_feat.device, dtype=c_feat.dtype))
        c_embed = c_sum / cnt.clamp(min=1)             # (B, enc_dim)

        # ---- Concatenate branches, then graph_features, then head ----
        out = torch.cat([g_embed, c_embed], dim=-1)    # (B, 2 * enc_dim)
        if hasattr(data, "graph_features"):
            out = torch.cat([out, data.graph_features], dim=-1)
        return self.head(out)
