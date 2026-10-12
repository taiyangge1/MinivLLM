"""Shared model components; parameter names match the checkpoint loader."""

import torch
from torch import nn

from myvllm.layers.activation import SiluAndMul
from myvllm.layers.linear import MergedColumnParallelLinear, RowParallelLinear


class GatedMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = False):
        super().__init__()
        self.gate_up = MergedColumnParallelLinear(hidden_size, [intermediate_size] * 2, bias=bias)
        self.activation = SiluAndMul()
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.activation(self.gate_up(x)))
