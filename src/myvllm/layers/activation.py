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
        self.register_buffer("output_scales", None, persistent=False)

    @torch.compile(options={"emulate_precision_casts": True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        # SiLU is one operation in eager execution: evaluate its internal math in
        # FP32, then round once before multiplying by the up projection.
        result = F.silu(x.float()).to(x.dtype) * y
        if self.output_scales is not None:
            # Preserve the pre-existing SiLU/product FP16 rounding boundary.
            result = (result.float() * self.output_scales.float()).to(x.dtype)
        return result
