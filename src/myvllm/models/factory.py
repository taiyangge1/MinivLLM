"""Architecture selection and checkpoint-specific RoPE settings."""

from myvllm.layers.rotary_embedding import RotaryEmbedding
from myvllm.models.llama import LlamaForCausalLM
from myvllm.models.qwen3 import Qwen3ForCausalLM


def build_model(config):
    shared = {
        key: config[key]
        for key in (
            "vocab_size",
            "hidden_size",
            "head_dim",
            "num_kv_heads",
            "rms_norm_epsilon",
            "intermediate_size",
            "ffn_bias",
            "num_layers",
            "block_size",
            "tie_word_embeddings",
        )
    }
    if config["model_type"] == "qwen3":
        model = Qwen3ForCausalLM(
            **shared,
            num_heads=config["num_heads"],
            qkv_bias=config["qkv_bias"],
            base=config["base"],
            max_position=config["max_position"],
        )
    elif config["model_type"] == "llama":
        model = LlamaForCausalLM(
            **shared,
            num_qo_heads=config["num_heads"],
            has_attn_bias=config["qkv_bias"],
            rope_base=config["base"],
            max_position_embeddings=config["max_position"],
        )
    else:
        raise ValueError(f"Unsupported model_type: {config['model_type']}")
    scaling = config.get("rope_scaling") or {}
    rope_type = scaling.get("rope_type", scaling.get("type", "default"))
    if rope_type not in {"default", "llama3"}:
        raise ValueError(f"Unsupported RoPE scaling: {rope_type}")
    # Share immutable frequency tables across layers rather than storing N copies.
    rotary = RotaryEmbedding(
        config["base"],
        config["head_dim"],
        config["max_position"],
        is_llama3=rope_type == "llama3",
        llama3_rope_factor=scaling.get("factor", 1.0),
        llama3_rope_high_freq_factor=scaling.get("high_freq_factor", 4.0),
        llama3_rope_low_freq_factor=scaling.get("low_freq_factor", 1.0),
        llama3_rope_original_max_position_embeddings=scaling.get(
            "original_max_position_embeddings", 8192
        ),
    )
    for layer in model.model.layers:
        layer.self_attn.rotary_emb = rotary
    return model
