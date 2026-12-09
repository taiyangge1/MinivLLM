"""Explicit first-milestone limits, separate from text engine configuration."""

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class MultimodalConfig:
    model: str
    dtype: str = "float16"
    max_model_length: int = 1024
    block_size: int = 32
    max_image_pixels: int = 448 * 448
    min_image_pixels: int = 32 * 32
    enforce_eager: bool = False
    gpu_memory_utilization: float = 0.85
    max_num_sequences: int = 1
    max_num_batched_tokens: int | None = None
    max_cached_blocks: int | None = None
    max_pending_requests: int = 16
    enable_chunked_prefill: bool = False
    max_prefill_chunk_tokens: int | None = None
    vision_cache_bytes: int = 0
    vision_cache_entries: int = 16
    vision_patch_backend: str = "gemm"
    optimize_inputs: bool = True
    weight_quantization: str | None = None
    weight_group_size: int = 128
    awq_checkpoint: str | None = None
    # Experimental routing/fusion: full-subset ABBA has not established a speedup.
    awq_prefill_optimized: bool = False
    # Independent MLP kernel policy; does not enable experimental scale fusion.
    awq_prefill_kernel: str = "legacy"
    awq_weight_layout: str = "row"
    kv_cache_quantization: str | None = None
    kv_cache_bits: int = 4
    kv_cache_group_size: int = 32
    kv_cache_residual_tokens: int = 64
    kv_cache_metadata_dtype: str = "float16"
    kv_cache_direct_write: bool = True

    def __post_init__(self):
        if not Path(self.model).is_dir():
            raise ValueError("A local pinned Qwen3-VL checkpoint directory is required")
        if self.dtype != "float16":
            raise ValueError("VL activations and unquantized modules require float16")
        for name in ("max_model_length", "block_size", "max_image_pixels", "min_image_pixels"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.block_size & (self.block_size - 1) or self.block_size < 16:
            raise ValueError("block_size must be a power of two >=16")
        if not 1024 <= self.min_image_pixels <= self.max_image_pixels <= 448 * 448:
            raise ValueError("Validated image pixel budget is 1024..200704")
        if type(self.enforce_eager) is not bool:
            raise ValueError("enforce_eager must be boolean")
        if self.vision_patch_backend not in ("gemv", "gemm"):
            raise ValueError("vision_patch_backend must be gemv or gemm")
        if type(self.optimize_inputs) is not bool:
            raise ValueError("optimize_inputs must be boolean")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0,1]")
        if type(self.enable_chunked_prefill) is not bool:
            raise ValueError("enable_chunked_prefill must be boolean")
        for name in ("max_num_sequences", "max_pending_requests", "vision_cache_entries"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_num_sequences > 8 or self.max_pending_requests < self.max_num_sequences:
            raise ValueError("Support 1..8 active sequences within max_pending_requests")
        for name in ("max_num_batched_tokens", "max_cached_blocks", "max_prefill_chunk_tokens"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        if self.max_prefill_chunk_tokens is not None and not self.enable_chunked_prefill:
            raise ValueError("Chunk limit requires chunked prefill")
        if not self.enable_chunked_prefill and self.token_budget < self.max_model_length:
            raise ValueError("Full prefill requires a token budget >= max_model_length")
        pages = (self.max_model_length + self.block_size - 1) // self.block_size
        if self.max_cached_blocks is not None and self.max_cached_blocks < pages:
            raise ValueError("KV capacity must fit one complete request")
        if (
            type(self.vision_cache_bytes) is not int
            or not 0 <= self.vision_cache_bytes <= 256 * 2**20
        ):
            raise ValueError("vision_cache_bytes must be 0..256 MiB (0 disables caching)")
        if self.weight_quantization not in (None, "awq"):
            raise ValueError("VL supports floating weights or a newly calibrated AWQ artifact")
        if self.weight_group_size != 128 or type(self.weight_group_size) is not int:
            raise ValueError("The VL calibration protocol uses group128")
        if self.weight_quantization == "awq" and not self.awq_checkpoint:
            raise ValueError("AWQ requires a VL calibration checkpoint")
        from myvllm.layers.w4_layout import LAYOUTS

        if self.awq_weight_layout not in LAYOUTS:
            raise ValueError("Unknown AWQ runtime weight layout")
        if self.awq_weight_layout != "row" and self.weight_quantization != "awq":
            raise ValueError("Repacked weight layout requires AWQ")
        if type(self.awq_prefill_optimized) is not bool:
            raise ValueError("awq_prefill_optimized must be boolean")
        if self.awq_prefill_kernel not in ("legacy", "pipeline"):
            raise ValueError("awq_prefill_kernel must be legacy or pipeline")
        from myvllm.config import normalize_config

        normalize_config(
            {
                name: getattr(self, name)
                for name in (
                    "weight_quantization",
                    "weight_group_size",
                    "awq_checkpoint",
                    "block_size",
                    "kv_cache_quantization",
                    "kv_cache_bits",
                    "kv_cache_group_size",
                    "kv_cache_residual_tokens",
                    "kv_cache_metadata_dtype",
                    "kv_cache_direct_write",
                )
            }
        )
        if self.kv_cache_quantization == "kivi" and (128 % self.kv_cache_group_size):
            raise ValueError("KV group must divide Qwen3-VL-2B head_dim128")

    @property
    def token_budget(self):
        return self.max_num_batched_tokens or (
            128 if self.enable_chunked_prefill else self.max_model_length * self.max_num_sequences
        )

    def to_dict(self):
        return asdict(self)
