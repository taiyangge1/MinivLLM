"""Independent affine, grouped KIVI reference. No Triton/engine dependency.

K groups span tokens within each physical page; V groups span features within a
single token/head. FP32 minima/scales, round-to-nearest-even, unsigned 2/4-bit
packing. A constant group has scale=1 and code=0 (exact reconstruction).
"""

import torch


def quantize_pages(x, bits, group_size, *, key, metadata_dtype=torch.float32):
    if bits not in (2, 4) or x.ndim != 4:
        raise ValueError("Expected 2/4 bits and [pages,tokens,heads,dim]")
    pages, tokens, heads, dim = x.shape
    if tokens % group_size or dim % group_size or dim % (8 // bits):
        raise ValueError("Groups and packed bytes must divide page dimensions")
    x = x.float()
    if key:
        groups = x.reshape(pages, tokens // group_size, group_size, heads, dim)
        lower = groups.amin(2, keepdim=True)
        upper = groups.amax(2, keepdim=True)
    else:
        groups = x.reshape(pages, tokens, heads, dim // group_size, group_size)
        lower = groups.amin(-1, keepdim=True)
        upper = groups.amax(-1, keepdim=True)
    scale = (upper - lower) / ((1 << bits) - 1)
    scale = torch.where(upper == lower, torch.ones_like(scale), scale)
    if metadata_dtype not in (torch.float16, torch.float32):
        raise ValueError("Metadata must be FP16 or FP32")
    if metadata_dtype == torch.float16:
        # Round parameters before encoding, so encoder/decoder use identical
        # scales; clamp finite range and guard subnormal scale underflow.
        lower = lower.clamp(-65504, 65504).half().float()
        scale = scale.clamp(2**-24, 65504).half().float()
    else:
        scale = scale.clamp_min(torch.finfo(torch.float32).tiny)
    codes = ((groups - lower) / scale).round().clamp(0, (1 << bits) - 1)
    codes = codes.reshape(pages, tokens, heads, dim).to(torch.int64)
    lanes = 8 // bits
    shifts = torch.arange(lanes, device=x.device) * bits
    packed = (codes.reshape(pages, tokens, heads, dim // lanes, lanes) << shifts).sum(-1)
    return (
        packed.to(torch.uint8),
        scale.squeeze(2 if key else -1).to(metadata_dtype),
        lower.squeeze(2 if key else -1).to(metadata_dtype),
    )


def dequantize_pages(packed, scale, lower, bits, group_size, *, key, dtype=torch.float32):
    if bits not in (2, 4) or packed.dtype != torch.uint8:
        raise ValueError("Expected uint8 packed 2/4-bit values")
    pages, tokens, heads, packed_dim = packed.shape
    lanes = 8 // bits
    shifts = torch.arange(lanes, device=packed.device) * bits
    scale, lower = scale.float(), lower.float()
    codes = ((packed.long()[..., None] >> shifts) & ((1 << bits) - 1)).float()
    if key:
        codes = codes.reshape(pages, tokens // group_size, group_size, heads, packed_dim * lanes)
        result = codes * scale[:, :, None] + lower[:, :, None]
    else:
        codes = codes.reshape(pages, tokens, heads, packed_dim * lanes // group_size, group_size)
        result = codes * scale[..., None] + lower[..., None]
    return result.reshape(pages, tokens, heads, packed_dim * lanes).to(dtype)
