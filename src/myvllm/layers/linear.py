"""Tensor-parallel projections with checkpoint loaders attached to parameters.

PyTorch stores linear weights as [output, input]. Column parallel splits output
rows; row parallel splits input columns and sums partial products across ranks.
"""

import torch
import torch.distributed as dist
from torch import nn


def _copy_checked(param, weight):
    if param.shape != weight.shape:
        raise ValueError(
            f"Shape mismatch: expected {tuple(param.shape)}, got {tuple(weight.shape)}"
        )
    param.data.copy_(weight)


def _require_shape(weight, expected):
    if tuple(weight.shape) != tuple(expected):
        raise ValueError(
            f"Checkpoint shape mismatch: expected {tuple(expected)}, got {tuple(weight.shape)}"
        )


class LinearBase(nn.Module):
    def __init__(self, input_size, output_size, bias=True, tp_dim=None):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank() if dist.is_initialized() else 0
        self.tp_size = dist.get_world_size() if dist.is_initialized() else 1
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader
        if bias:
            self.bias = nn.Parameter(torch.zeros(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def weight_loader(self, param, loaded_weights):
        _copy_checked(param, loaded_weights)

    def _linear(self, x, bias):
        if self.weight is None:
            from myvllm.layers.rtn import linear

            return linear(
                x,
                self.qweight,
                self.weight_scales,
                self.weight_group_size,
                bias,
                zero_points=getattr(self, "weight_zero_points", None),
                workspace=getattr(self, "_awq_workspace", None),
                split_k=getattr(self, "_awq_split_k", 0),
                vl_prefill=getattr(self, "_awq_vl_prefill", False),
                prefill_kernel=getattr(self, "_awq_prefill_kernel", False),
                weight_layout=getattr(self, "_w4_weight_layout", "row"),
                input_scales=(
                    None
                    if getattr(self, "input_scale_fused", False)
                    else getattr(self, "input_scales", None)
                ),
            )
        return nn.functional.linear(x, self.weight, bias)

    def forward(self, x):
        return self._linear(x, self.bias)


class ReplicatedLinear(LinearBase):
    """Every rank keeps the complete parameter."""


class ColumnParallelLinear(LinearBase):
    def __init__(self, input_size, output_size, bias=True):
        size = dist.get_world_size() if dist.is_initialized() else 1
        if output_size % size:
            raise ValueError("Output size must be divisible by tensor parallel size")
        super().__init__(input_size, output_size // size, bias, tp_dim=0)

    def weight_loader(self, param, loaded_weights):
        expected = (param.shape[0] * self.tp_size, *param.shape[1:])
        _require_shape(loaded_weights, expected)
        shard = loaded_weights.narrow(0, self.tp_rank * param.shape[0], param.shape[0])
        _copy_checked(param, shard)


class MergedColumnParallelLinear(ColumnParallelLinear):
    def __init__(self, input_size, output_sizes: list[int], bias=True):
        size = dist.get_world_size() if dist.is_initialized() else 1
        if not output_sizes or any(output < 1 or output % size for output in output_sizes):
            raise ValueError("Each packed output size must be positive and divisible by TP size")
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(self, param, loaded_weights, loaded_weight_id: int):
        if loaded_weight_id not in range(len(self.output_sizes)):
            raise ValueError(f"Unknown packed projection: {loaded_weight_id}")
        full_size = self.output_sizes[loaded_weight_id]
        _require_shape(loaded_weights, (full_size, *param.shape[1:]))
        width = full_size // self.tp_size
        offset = sum(self.output_sizes[:loaded_weight_id]) // self.tp_size
        destination = param.data.narrow(0, offset, width)
        source = loaded_weights.narrow(0, self.tp_rank * width, width)
        _copy_checked(destination, source)


class QKVColumnParallelLinear(MergedColumnParallelLinear):
    def __init__(self, input_size, head_size, num_heads, num_kv_heads=None, bias=False):
        size = dist.get_world_size() if dist.is_initialized() else 1
        num_kv_heads = num_kv_heads or num_heads
        if num_heads % size or num_kv_heads % size or num_heads % num_kv_heads:
            raise ValueError("Query/KV heads must divide evenly across TP ranks and GQA groups")
        self.head_size = head_size
        self.num_heads, self.num_kv_heads = num_heads // size, num_kv_heads // size
        self.output_size = head_size * (self.num_heads + 2 * self.num_kv_heads)
        super().__init__(
            input_size,
            [head_size * num_heads, head_size * num_kv_heads, head_size * num_kv_heads],
            bias,
        )

    def weight_loader(self, param, loaded_weights, load_weight_id: str):
        if load_weight_id not in {"q", "k", "v"}:
            raise ValueError(f"Unknown QKV projection: {load_weight_id}")
        super().weight_loader(param, loaded_weights, {"q": 0, "k": 1, "v": 2}[load_weight_id])


class RowParallelLinear(LinearBase):
    def __init__(self, input_size, output_size, bias=True):
        size = dist.get_world_size() if dist.is_initialized() else 1
        if input_size % size:
            raise ValueError("Input size must be divisible by tensor parallel size")
        super().__init__(input_size // size, output_size, bias, tp_dim=1)

    def weight_loader(self, param, loaded_weights):
        if param.ndim == 1:
            _copy_checked(param, loaded_weights)  # Bias is replicated, not sharded.
            return
        _require_shape(loaded_weights, (param.shape[0], param.shape[1] * self.tp_size))
        source = loaded_weights.narrow(1, self.tp_rank * param.shape[1], param.shape[1])
        _copy_checked(param, source)

    def forward(self, x):
        result = self._linear(x, None)
        if self.tp_size > 1:
            dist.all_reduce(result, op=dist.ReduceOp.SUM)
        # Adding before all_reduce would multiply this replicated bias by TP size.
        return result if self.bias is None else result + self.bias
