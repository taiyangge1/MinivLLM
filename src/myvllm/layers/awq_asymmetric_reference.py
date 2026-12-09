"""Independent U4/group-FP16-scale/packed-U4-zero reference.

Quantization arithmetic matches the frozen upstream FP16 pseudo quantizer:
FP16 range subtraction, FP16 division, ties-to-even, integer zero in [0,15].
Even input/group indices occupy the low nibble. Partial groups pad with zero.
"""

import torch
import torch.nn.functional as F

FORMAT = "minivllm-awq-asymmetric-v1"


@torch.no_grad()
def quantize_weight(weight, group_size=128):
    if weight.ndim != 2 or min(weight.shape) < 1 or weight.dtype != torch.float16:
        raise ValueError("Asymmetric AWQ requires nonempty FP16 [output,input] weights")
    if group_size not in (32, 64, 128) or not torch.isfinite(weight).all():
        raise ValueError("Invalid asymmetric group size or nonfinite weight")
    n, k = weight.shape
    padded = (k + group_size - 1) // group_size * group_size
    w = F.pad(weight, (0, padded - k)).reshape(n, -1, group_size)
    lo, hi = w.amin(-1), w.amax(-1)
    scales = (hi - lo).clamp_min(1e-5) / 15
    zeros = (-torch.round(lo / scales)).clamp(0, 15)
    codes = (
        (torch.round(w / scales.unsqueeze(-1)) + zeros.unsqueeze(-1))
        .clamp(0, 15)
        .to(torch.uint8)
        .reshape(n, padded)
    )
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    z = zeros.to(torch.uint8)
    if z.shape[1] % 2:
        z = F.pad(z, (0, 1))
    zp = z[:, ::2] | (z[:, 1::2] << 4)
    if not torch.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError("Asymmetric FP16 quantizer range overflow")
    return packed.contiguous(), scales.contiguous(), zp.contiguous()


@torch.no_grad()
def dequantize_weight(packed, scales, zero_points, input_size, group_size=128):
    n = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(n, -1).float()
    zeros = (
        torch.stack((zero_points & 15, zero_points >> 4), -1)
        .reshape(n, -1)[:, : scales.shape[1]]
        .float()
    )
    rebuilt = (codes.reshape(n, -1, group_size) - zeros.unsqueeze(-1)) * scales.float().unsqueeze(
        -1
    )
    return rebuilt.reshape(n, -1)[:, :input_size].half().contiguous()
