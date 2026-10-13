import torch
import torch.nn as nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):
    """
    A custom activation layer that applies the SiLU (Sigmoid Linear Unit) activation
    function followed by element-wise multiplication with the input tensor.
    """

    def __init__(self):
        super().__init__()

    @torch.compile(options={"emulate_precision_casts": True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        # SiLU is one operation in eager execution: evaluate its internal math in
        # FP32, then round once before multiplying by the up projection.
        return F.silu(x.float()).to(x.dtype) * y
