"""RMS normalization (not mean-subtracting LayerNorm)."""

import torch


class RMSNorm(torch.nn.Module):
    def __init__(self, gamma: torch.Tensor, eps: float = 1e-5):
        super().__init__()
        self.weight = torch.nn.Parameter(gamma.detach().clone())
        self.eps = eps

    @property
    def gamma(self):
        return self.weight

    # Keep the FP32 -> model-dtype rounding before multiplication by the weight.
    @torch.compile(options={"emulate_precision_casts": True})
    def rms_forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accumulate variance in FP32 so FP16 squares cannot overflow.
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            return self.rms_forward(x)
        residual = x + residual
        return self.rms_forward(residual), residual


LayerNorm = RMSNorm
