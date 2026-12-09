"""Independent PyTorch reference for symmetric, grouped RTN INT4 weights.

Rows are output channels; groups run along input channels. Stored FP16 scales
are used for encoding as well as reconstruction. Nibble = signed code + 8.
"""

import torch
import torch.nn.functional as F


@torch.no_grad()
def quantize_weight(weight, group_size=128):
    if weight.ndim != 2 or min(weight.shape) < 1:
        raise ValueError("RTN requires a nonempty [output, input] weight")
    if group_size not in (32, 64, 128):
        raise ValueError("RTN group size must be 32, 64 or 128")
    if not weight.is_floating_point() or not torch.isfinite(weight).all():
        raise ValueError("RTN weights must be finite floating point")
    n, k = weight.shape
    padded = (k + group_size - 1) // group_size * group_size
    groups = F.pad(weight.float(), (0, padded - k)).reshape(n, -1, group_size)
    maximum = groups.abs().amax(-1)
    scales = torch.where(maximum == 0, 1.0, maximum / 7)
    scales = scales.clamp(2**-24, 65504).half()
    codes = (groups / scales.float().unsqueeze(-1)).round().clamp(-8, 7).to(torch.int16)
    codes = (codes.reshape(n, padded) + 8).to(torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.contiguous(), scales.contiguous()


@torch.no_grad()
def dequantize_weight(packed, scales, input_size, group_size=128):
    n = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(n, -1)
    signed = codes.to(torch.float32) - 8
    rebuilt = signed.reshape(n, -1, group_size) * scales.float().unsqueeze(-1)
    return rebuilt.reshape(n, -1)[:, :input_size].half().contiguous()
