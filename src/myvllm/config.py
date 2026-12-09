"""Normalize configuration before allocating GPU resources."""

import math
import warnings

DEFAULTS = dict(
    model_name_or_path="Qwen/Qwen3-0.6B",
    world_size=1,
    block_size=256,
    max_num_sequences=16,
    max_num_batched_tokens=4096,
    max_model_length=2048,
    gpu_memory_utilization=0.8,
    enforce_eager=True,
    enable_chunked_prefill=False,
    enable_prefix_caching=False,
    prefill_scheduler="fifo",
    max_prefill_chunk_tokens=None,
    prefill_aging_steps=8,
    max_cached_blocks=None,
    distributed_timeout=120,
    weight_quantization=None,
    weight_bits=4,
    weight_group_size=128,
    awq_checkpoint=None,
    kv_cache_quantization=None,
    kv_cache_bits=4,
    kv_cache_group_size=32,
    kv_cache_residual_tokens=256,
    kv_cache_metadata_dtype="float16",
    kv_cache_direct_write=True,
)


def normalize_config(config: dict) -> dict:
    """Copy input and translate legacy aliases; internals only use canonical keys."""
    config = dict(config)
    for old, new in {
        "max_num_seqs": "max_num_sequences",
        "max_num_batch_tokens": "max_num_batched_tokens",
        "num_qo_heads": "num_heads",
        "has_attn_bias": "qkv_bias",
        "rope_base": "base",
        "max_position_embeddings": "max_position",
    }.items():
        if old in config:
            if new in config and config[new] != config[old]:
                raise ValueError(f"Conflicting configuration: {old} and {new}")
            warnings.warn(f"{old} is deprecated; use {new}", DeprecationWarning, stacklevel=2)
            config[new] = config.pop(old)
    known = set(DEFAULTS) | {
        "vocab_size",
        "hidden_size",
        "num_heads",
        "head_dim",
        "num_kv_heads",
        "intermediate_size",
        "num_layers",
        "rms_norm_epsilon",
        "tie_word_embeddings",
        "qkv_bias",
        "ffn_bias",
        "base",
        "max_position",
        "scale",
        "dtype",
        "eos",
        "init_method",
        "shm_bytes",
        "model_type",
    }
    if unknown := set(config) - known:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    if config.get("scale", 1) != 1:
        raise ValueError("Custom attention scale is unsupported; checkpoint scaling is used")
    result = DEFAULTS | config
    if result["prefill_scheduler"] not in {"fifo", "fair"}:
        raise ValueError("prefill_scheduler must be fifo or fair")
    chunk = result["max_prefill_chunk_tokens"]
    if chunk is not None and (isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1):
        raise ValueError("max_prefill_chunk_tokens must be a positive integer or None")
    for key in (
        "world_size",
        "block_size",
        "max_num_sequences",
        "max_num_batched_tokens",
        "max_model_length",
        "distributed_timeout",
        "prefill_aging_steps",
    ):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not result["enable_chunked_prefill"] and (
        result["prefill_scheduler"] != "fifo" or chunk is not None
    ):
        raise ValueError("Prefill fairness and chunk limits require enable_chunked_prefill")
    utilization = result["gpu_memory_utilization"]
    if (
        not isinstance(utilization, (int, float))
        or not math.isfinite(utilization)
        or not 0 < utilization <= 1
    ):
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    capacity = result["max_cached_blocks"]
    if capacity is not None and (
        isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1
    ):
        raise ValueError("max_cached_blocks must be a positive integer or None")
    if not isinstance(result["enforce_eager"], bool):
        raise ValueError("enforce_eager must be a boolean")
    if not isinstance(result["enable_chunked_prefill"], bool):
        raise ValueError("enable_chunked_prefill must be a boolean")
    if not isinstance(result["enable_prefix_caching"], bool):
        raise ValueError("enable_prefix_caching must be a boolean")
    if "shm_bytes" in result and (
        not isinstance(result["shm_bytes"], int) or result["shm_bytes"] < 1024
    ):
        raise ValueError("shm_bytes must be an integer >= 1024")
    if result["weight_quantization"] not in {None, "rtn", "awq"}:
        raise ValueError("weight_quantization must be None, rtn or awq")
    if result["weight_quantization"] == "awq" and not result["awq_checkpoint"]:
        raise ValueError("AWQ requires an offline calibrated awq_checkpoint directory")
    if result["weight_quantization"] in {"rtn", "awq"}:
        if type(result["weight_bits"]) is not int or result["weight_bits"] != 4:
            raise ValueError("RTN currently supports 4-bit weights")
        if type(result["weight_group_size"]) is not int or result["weight_group_size"] not in (
            32,
            64,
            128,
        ):
            raise ValueError("RTN group size must be 32, 64 or 128")
        if result["world_size"] != 1:
            raise ValueError("RTN W4A16 currently supports a single GPU")
        if "dtype" in result and str(result["dtype"]).removeprefix("torch.") != "float16":
            raise ValueError("RTN W4A16 requires float16 model dtype")
    if result["kv_cache_quantization"] not in {None, "kivi"}:
        raise ValueError("kv_cache_quantization must be None or kivi")
    if result["kv_cache_quantization"] == "kivi":
        if result["kv_cache_metadata_dtype"] not in {"float16", "float32"}:
            raise ValueError("KIVI metadata dtype must be float16 or float32")
        if not isinstance(result["kv_cache_direct_write"], bool):
            raise ValueError("kv_cache_direct_write must be a boolean")
        bits, group = result["kv_cache_bits"], result["kv_cache_group_size"]
        block, residual = result["block_size"], result["kv_cache_residual_tokens"]
        if isinstance(bits, bool) or not isinstance(bits, int) or bits not in (2, 4):
            raise ValueError("KIVI supports 2 or 4 bits")
        if (
            isinstance(group, bool)
            or not isinstance(group, int)
            or group < 8
            or group & (group - 1)
        ):
            raise ValueError("KIVI group size must be a power of two >=8")
        if block & (block - 1) or block % group:
            raise ValueError("KIVI page must be a power of two divisible by group size")
        if (
            isinstance(residual, bool)
            or not isinstance(residual, int)
            or residual < block
            or residual % block
        ):
            raise ValueError("KIVI residual tokens must be a positive multiple of page size")
    return result


def resolve_model_config(config: dict) -> dict:
    """Checkpoint metadata is authoritative, including for renamed local folders."""
    from transformers import AutoConfig, GenerationConfig

    result = normalize_config(config)
    hf = AutoConfig.from_pretrained(result["model_name_or_path"])
    if hf.model_type not in {"qwen3", "llama"}:
        raise ValueError(f"Unsupported model_type: {hf.model_type}")
    if getattr(hf, "hidden_act", "silu") != "silu":
        raise ValueError("Only SiLU gated MLP is supported")
    if getattr(hf, "use_sliding_window", False):
        raise ValueError("Sliding-window attention is not implemented")
    scaling = getattr(hf, "rope_scaling", None) or {}
    if scaling.get("rope_type", scaling.get("type", "default")) not in {"default", "llama3"}:
        raise ValueError("Only default and llama3 RoPE scaling are implemented")
    metadata = dict(
        model_type=hf.model_type,
        vocab_size=hf.vocab_size,
        hidden_size=hf.hidden_size,
        num_heads=hf.num_attention_heads,
        head_dim=getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads,
        num_kv_heads=hf.num_key_value_heads,
        intermediate_size=hf.intermediate_size,
        num_layers=hf.num_hidden_layers,
        rms_norm_epsilon=hf.rms_norm_eps,
        tie_word_embeddings=hf.tie_word_embeddings,
        qkv_bias=getattr(hf, "attention_bias", False),
        ffn_bias=getattr(hf, "mlp_bias", False),
        base=hf.rope_theta,
    )
    for key, value in metadata.items():
        if key in result and result[key] != value:
            raise ValueError(f"{key}={result[key]} disagrees with checkpoint value {value}")
    result.update(metadata)
    if result["max_model_length"] > hf.max_position_embeddings:
        raise ValueError("max_model_length exceeds the checkpoint position limit")
    result["max_position"] = result["max_model_length"]
    result["rope_scaling"] = getattr(hf, "rope_scaling", None)
    result["dtype"] = result.get(
        "dtype", getattr(hf, "dtype", None) or getattr(hf, "torch_dtype", None) or "float32"
    )
    if (
        result["weight_quantization"] in {"rtn", "awq"}
        and str(result["dtype"]).removeprefix("torch.") != "float16"
    ):
        raise ValueError("RTN W4A16 requires float16 model dtype")
    if "eos" not in result:
        # Instruct checkpoints may list several stop IDs in generation_config
        # (for example Llama end-of-turn), beyond config.eos_token_id.
        try:
            generation = GenerationConfig.from_pretrained(result["model_name_or_path"])
            result["eos"] = generation.eos_token_id
        except OSError:
            result["eos"] = hf.eos_token_id
        if result["eos"] is None:
            result["eos"] = hf.eos_token_id
    if result["kv_cache_quantization"] == "kivi":
        if result["head_dim"] % result["kv_cache_group_size"]:
            raise ValueError("KIVI group size must divide head_dim")
        if result["block_size"] * result["head_dim"] > 32768:
            raise ValueError("KIVI page/head tile exceeds 32768 elements")
    tp = result["world_size"]
    if result["num_heads"] % tp or result["num_kv_heads"] % tp or result["intermediate_size"] % tp:
        raise ValueError(
            "Attention heads, KV heads and intermediate_size must be divisible by world_size"
        )
    if result["head_dim"] < 16 or result["head_dim"] & (result["head_dim"] - 1):
        raise ValueError("Triton attention requires a power-of-two head_dim >= 16")
    return result
