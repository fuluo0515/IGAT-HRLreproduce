import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops
import torch_geometric as pyg
from torch_geometric.typing import OptPairTensor
from torch import Tensor
import typing
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.typing import (
    Adj,
    NoneType,
    OptPairTensor,
    OptTensor,
    Size,
    SparseTensor,
    torch_sparse,
)
from torch_geometric.utils import (
    add_self_loops,
    is_torch_sparse_tensor,
    remove_self_loops,
    softmax,
)
from torch_geometric.utils.sparse import set_sparse_value

if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload
from torch_geometric.nn import GATConv

class IntervenedGATConv(GATConv):
    def __init__(self, in_dim, out_dim, heads=1, signal_weight=5.0, **kwargs):
        super().__init__(
            in_channels=in_dim,
            out_channels=out_dim,
            heads=heads,
            concat=True,
            bias=True,
            **kwargs
        )
        self.signal_weight = signal_weight

    def forward(self, x, edge_index, signal_flag=None):

        out = super().forward(x, edge_index)

        if signal_flag is not None:

            boost = 1.0 + self.signal_weight * signal_flag
            out = out * boost


        return out

class IntervenedGNN_Net(nn.Module):

    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        if in_dim != 2 * out_dim:
            raise ValueError('IGAT expects baseline and intervention features of equal width')
        self.metric_dim = out_dim
        # Fixed training-only statistics, saved with the network and never optimized.
        self.register_buffer('input_mean', torch.zeros(out_dim, dtype=torch.float64))
        self.register_buffer('input_scale', torch.ones(out_dim, dtype=torch.float64))
        self.register_buffer('normalization_fitted', torch.tensor(False))
        self.conv1 = IntervenedGATConv(in_dim, hidden_dim, heads=4)
        self.attention_layer = nn.MultiheadAttention(embed_dim=hidden_dim * 4, num_heads=4, batch_first=True)
        self.conv2 = IntervenedGATConv(hidden_dim * 4, out_dim)

    def set_input_normalization(self, mean, scale):
        mean = torch.as_tensor(mean, dtype=torch.float64, device=self.input_mean.device)
        scale = torch.as_tensor(scale, dtype=torch.float64, device=self.input_scale.device)
        if mean.shape != self.input_mean.shape or scale.shape != self.input_scale.shape:
            raise ValueError('Input normalization feature order/shape mismatch')
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError('Input normalization needs finite means and positive scales')
        self.input_mean.copy_(mean)
        self.input_scale.copy_(scale)
        self.normalization_fitted.fill_(True)

    def normalize_input(self, x):
        if x.ndim != 2 or x.shape[1] != 2 * self.metric_dim:
            raise ValueError('IGAT input width mismatch')
        # Subtract before casting to float32, preserving small differences in byte metrics.
        baseline = (x[:, :self.metric_dim].to(torch.float64) - self.input_mean) / self.input_scale
        dtype = self.conv1.lin.weight.dtype
        normalized = torch.cat([baseline.to(dtype), x[:, self.metric_dim:].to(dtype)], dim=1)
        if not torch.isfinite(normalized).all():
            raise ValueError('Nonfinite standardized IGAT input')
        return normalized

    def forward(self, x, edge_index, signal_flag, batch=None):

        x = self.normalize_input(x)

        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        if batch.shape != (x.size(0),) or batch.dtype != torch.long:
            raise ValueError('batch must contain one integer graph ID per node')
        if batch.numel() == 0 or (batch[1:] < batch[:-1]).any():
            raise ValueError('Graphs must be nonempty and nodes grouped by graph')
        if edge_index.numel() and (batch[edge_index[0]] != batch[edge_index[1]]).any():
            raise ValueError('Edges must not cross independent samples')
        if signal_flag is not None:
            signal_flag = signal_flag.to(device=x.device, dtype=x.dtype)

        x = F.elu(self.conv1(x, edge_index, signal_flag))

        # Each time-window graph is an independent sequence of component nodes.
        # Padding is masked; nodes in other samples are never attention keys.
        from torch_geometric.utils import to_dense_batch
        dense, valid = to_dense_batch(x, batch)
        attended, _ = self.attention_layer(
            dense, dense, dense, key_padding_mask=~valid, need_weights=False)
        x = attended[valid]

        x = self.conv2(x, edge_index)

        return x
