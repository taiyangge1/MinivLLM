"""Native paged text decoder plus the Transformers Qwen3-VL vision encoder."""

from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionModel,
    Qwen3VLVisionPatchEmbed,
)

from myvllm.layers.rotary_embedding import apply_rotary_pos_emb
from myvllm.models.qwen3 import Qwen3ForCausalLM
from myvllm.utils.context import get_context
from myvllm.utils.loader import PACKED_PROJECTIONS, default_weight_loader


class GemvPatchEmbed(Qwen3VLVisionPatchEmbed):
    """Keep HF Conv3d's GEMV rounding, initialize the entire bias in one op.

    The processor already packs one complete C,T,H,W patch per row. HF's slow
    Conv3d fills each output channel separately from a device scalar, causing
    O(patches * channels) tiny DtoD copies. One broadcast initialization plus
    one addmv per patch preserves the original GEMV accumulation and bias.
    Parameters/checkpoint paths and FP16 dtype remain unchanged.
    """

    use_optimized = True
    # Calibration retains the old GEMV rounding unless explicitly selected.
    backend = "gemv"

    @torch.inference_mode()
    def forward(self, hidden_states):
        if not self.use_optimized:
            return super().forward(hidden_states)
        weight = self.proj.weight.flatten(1)
        pixels = hidden_states.reshape(-1, weight.shape[1]).to(weight.dtype)
        if self.backend == "gemm":
            # The old GEMV accumulates with the bias in FP32. FP16 GEMM's
            # accumulation/bias boundary measurably perturbs DeepStack features.
            return torch.nn.functional.linear(
                pixels.float(), weight.float(), self.proj.bias.float()
            ).to(weight.dtype)
        output = self.proj.bias.expand(pixels.shape[0], -1).clone()
        for row, dest in zip(pixels.unbind(0), output.unbind(0)):
            torch.addmv(dest, weight, row, out=dest)
        return output


class InterleavedMRoPE(torch.nn.Module):
    def __init__(self, head_dim, base, sections):
        super().__init__()
        if len(sections) != 3 or sum(sections) != head_dim // 2:
            raise ValueError("MRoPE sections must partition half the attention head")
        self.sections = tuple(sections)
        self.register_buffer(
            "inv_freq",
            1 / base ** (torch.arange(0, head_dim, 2).float() / head_dim),
            persistent=False,
        )

    def tables(self, positions, dtype):
        """Compute once per decoder forward; all layers share these positions."""
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        frequencies = positions.float().unsqueeze(-1) * self.inv_freq.float()
        mixed = frequencies[0].clone()
        for axis in (1, 2):
            indexes = slice(axis, self.sections[axis] * 3, 3)
            mixed[:, indexes] = frequencies[axis, :, indexes]
        return mixed.cos().to(dtype), mixed.sin().to(dtype)

    def forward(self, positions, query, key):
        # The native decoder supplies shared tables. Standalone callers retain
        # the position-tensor interface used by the independent HF checks.
        cos, sin = (
            positions if isinstance(positions, tuple) else self.tables(positions, query.dtype)
        )
        if query.is_cuda and query.dtype == torch.float16 and query.ndim == key.ndim == 3:
            from myvllm.multimodal.rotary import rotate

            return rotate(query, key, cos, sin)
        return apply_rotary_pos_emb(query, cos, sin), apply_rotary_pos_emb(key, cos, sin)


class Qwen3VLDecoder(Qwen3ForCausalLM):
    """Reuse projections/kernels, with explicit HF residual and DeepStack order."""

    def __init__(self, hf_config, *, block_size):
        c = hf_config.text_config
        super().__init__(
            vocab_size=c.vocab_size,
            hidden_size=c.hidden_size,
            num_heads=c.num_attention_heads,
            head_dim=c.head_dim,
            num_kv_heads=c.num_key_value_heads,
            rms_norm_epsilon=c.rms_norm_eps,
            qkv_bias=c.attention_bias,
            base=c.rope_theta,
            max_position=1,
            intermediate_size=c.intermediate_size,
            ffn_bias=False,
            num_layers=c.num_hidden_layers,
            tie_word_embeddings=c.tie_word_embeddings,
            block_size=block_size,
        )
        # Keep RoPE coefficients FP32 even when the model's parameters are FP16.
        self.mrope_settings = (c.head_dim, c.rope_theta, c.rope_scaling["mrope_section"])
        self.visual = Qwen3VLVisionModel(hf_config.vision_config)
        self.visual.patch_embed = GemvPatchEmbed(hf_config.vision_config)

    def install_mrope(self):
        rotary = InterleavedMRoPE(*self.mrope_settings).to(self.model.embed_tokens.weight.device)
        for layer in self.model.layers:
            layer.self_attn.rotary_emb = rotary

    def forward(
        self, input_ids, *, inputs_embeds=None, visual_indices=None, deepstack=None, trace=None
    ):
        hidden = self.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if trace is not None:
            trace["embedding"] = hidden.detach().clone()
        # Keep tables local to this forward: no stale positions across requests,
        # chunks, eager calls or CUDA Graph capture/replay.
        positions = self.model.layers[0].self_attn.rotary_emb.tables(
            get_context().positions, hidden.dtype
        )
        for index, layer in enumerate(self.model.layers):
            residual = hidden
            hidden = residual + layer.self_attn(layer.input_layernorm(hidden), positions=positions)
            residual = hidden
            hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))
            if deepstack is not None and index < len(deepstack):
                # Assignment preserves the same FP16 addition boundary as HF.
                hidden[visual_indices] = hidden[visual_indices].clone() + deepstack[index]
            if trace is not None and index in (0, 1, 2, 13, 27):
                trace[f"layer_{index}"] = hidden.detach().clone()
        hidden = self.model.norm(hidden)
        if trace is not None:
            trace["final"] = hidden.detach().clone()
        return hidden


def load_multimodal_weights(model, path):
    """Stream only one checkpoint tensor at a time, respecting fused QKV/GateUp."""
    params = dict(model.named_parameters(remove_duplicate=False))
    loaded, pieces = set(), {}
    files = sorted(Path(path).glob("*.safetensors"))
    if not files:
        raise ValueError("No local safetensors checkpoint")
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as checkpoint:
            for name in checkpoint.keys():
                target = name.replace("model.language_model.", "model.", 1)
                if name.startswith("model.visual."):
                    target = name.removeprefix("model.")
                selector = None
                if not target.startswith("visual."):
                    for source, (packed, shard) in PACKED_PROJECTIONS.items():
                        if f".{source}." in target:
                            target = target.replace(f".{source}.", f".{packed}.")
                            selector = shard
                            break
                if target not in params:
                    raise ValueError(f"Unexpected multimodal checkpoint tensor: {name}")
                parameter = params[target]
                loader = getattr(parameter, "weight_loader", default_weight_loader)
                value = checkpoint.get_tensor(name)
                if selector is None:
                    loader(parameter, value)
                    loaded.add(id(parameter))
                else:
                    loader(parameter, value, selector)
                    pieces.setdefault(target, set()).add(selector)
    for target, seen in pieces.items():
        expected = {"q", "k", "v"} if ".qkv_projection." in target else {0, 1}
        if seen != expected:
            raise ValueError(f"Incomplete multimodal projection {target}: {seen}")
        loaded.add(id(params[target]))
    missing = [name for name, parameter in params.items() if id(parameter) not in loaded]
    if missing:
        raise ValueError(f"Uninitialized multimodal weights: {missing}")
    return len(loaded)
