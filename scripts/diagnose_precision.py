"""Causal numerical diagnosis; counterfactuals never change the production engine.

Layerwise probes use identical HF inputs to avoid attributing upstream drift to
later operators. Cached probes retain scheduling, paged storage and checkpoint
loading, replacing only arithmetic. Run each dtype in a fresh process.
"""

import argparse
import gc
import hashlib
import math
import sys
import tempfile
import types
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from myvllm.config import resolve_model_config
from myvllm.layers.activation import SiluAndMul
from myvllm.layers.attention import Attention, store_kvcache
from myvllm.layers.embedding_head import ParallelLMHead
from myvllm.layers.layernorm import RMSNorm
from myvllm.layers.linear import LinearBase, MergedColumnParallelLinear, RowParallelLinear
from myvllm.layers.rotary_embedding import RotaryEmbedding
from myvllm.models.factory import build_model
from myvllm.utils.context import get_context, reset_context, set_context
from myvllm.utils.experiment import ROOT, experiment_report, save_report
from myvllm.utils.loader import load_weights_from_checkpoint

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def difference(actual, reference):
    actual, reference = actual.float(), reference.float()
    delta = actual - reference
    return {
        "max_abs": delta.abs().max().item(),
        "mean_abs": delta.abs().mean().item(),
        "relative_l2": (delta.norm() / reference.norm().clamp_min(1e-12)).item(),
        "different_elements": (actual != reference).sum().item(),
        "elements": actual.numel(),
    }


def logit_difference(actual, reference):
    result = difference(actual, reference)
    a, b = actual.float().log_softmax(-1), reference.float().log_softmax(-1)
    result.update(
        argmax_match=actual.argmax().item() == reference.argmax().item(),
        kl_reference_to_actual=(b.exp() * (b - a)).sum().item(),
        total_variation=((a.exp() - b.exp()).abs().sum() / 2).item(),
    )
    return result


def dense_attention(q, k, v, scale, prefix=0, fp32=False):
    """HF eager rounding, or FP32 mathematical control, on exactly the same Q/K/V."""
    dtype = q.dtype
    groups = q.shape[1] // k.shape[1]
    q = q.transpose(0, 1)
    k = k.repeat_interleave(groups, dim=1).transpose(0, 1)
    v = v.repeat_interleave(groups, dim=1).transpose(0, 1)
    if fp32:
        q, k, v = q.float(), k.float(), v.float()
    scores = (q @ k.transpose(-1, -2)) * scale
    allowed = torch.arange(k.shape[1], device=q.device)[None, :] <= (
        prefix + torch.arange(q.shape[1], device=q.device)[:, None]
    )
    scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    weights = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
    return (weights @ v).transpose(0, 1).reshape(q.shape[1], -1).to(dtype)


def eager_attention(self, q, k, v):
    """Diagnostic-only fallback retaining actual paged KV storage and slot mapping."""
    context = get_context()
    if self.k_cache.numel() and context.slot_mapping is not None:
        store_kvcache(k, v, self.k_cache, self.v_cache, context.slot_mapping, self.block_size)
    scale = self.scale / self.head_dim**0.5
    if context.is_prefill:
        bounds = context.cu_seqlens_q.tolist()
    else:
        bounds = list(range(q.shape[0] + 1))
    outputs = []
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        if context.block_tables is None:
            keys, values, prefix = k[start:end], v[start:end], 0
        else:
            length = int(context.context_lens[i])
            if not length:
                outputs.append(torch.zeros_like(q[start:end]).reshape(end - start, -1))
                continue
            tokens = torch.arange(length, device=q.device)
            blocks = context.block_tables[i, tokens // self.block_size].long()
            offsets = tokens % self.block_size
            keys = self.k_cache[blocks, offsets]
            values = self.v_cache[blocks, offsets]
            prefix = length - (end - start)
        outputs.append(dense_attention(q[start:end], keys, values, scale, prefix))
    return torch.cat(outputs)


def eager_norm(self, x, residual=None):
    if residual is None:
        return RMSNorm.rms_forward.__wrapped__(self, x)
    residual = x + residual
    return RMSNorm.rms_forward.__wrapped__(self, residual), residual


def gpu_eager_rope(self, positions, query, key):
    # HF computes frequencies/trigonometry on the activation device. CPU-built
    # tables can cross a low-precision rounding midpoint at long positions.
    inverse = self.inv_freq.to(query.device)
    angles = positions.float()[:, None] * inverse[None, :]
    cos, sin = angles.cos().to(query.dtype), angles.sin().to(query.dtype)
    cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
    return apply_rotary_pos_emb(query, key, cos, sin, unsqueeze_dim=1)


def separate_projections(self, x):
    sizes = [width // self.tp_size for width in self.output_sizes]
    weights = self.weight.split(sizes, 0)
    biases = self.bias.split(sizes, 0) if self.bias is not None else [None] * len(sizes)
    return torch.cat([torch.nn.functional.linear(x, w, b) for w, b in zip(weights, biases)], -1)


EAGER = {
    RMSNorm: eager_norm,
    RotaryEmbedding: gpu_eager_rope,
    MergedColumnParallelLinear: separate_projections,
    SiluAndMul: SiluAndMul.forward.__wrapped__,
    Attention: eager_attention,
}


@contextmanager
def arithmetic(model, classes):
    originals = []
    try:
        for module in model.modules():
            for cls in classes:
                if isinstance(module, cls):
                    originals.append((module, module.forward))
                    module.forward = types.MethodType(EAGER[cls], module)
        yield
    finally:
        for module, forward in originals:
            module.forward = forward


@torch.inference_mode()
def layerwise(model_path, dtype, lengths):
    config = resolve_model_config(
        dict(model_name_or_path=model_path, dtype=dtype, max_model_length=2048, block_size=16)
    )
    if config["model_type"] != "qwen3":
        raise ValueError("Layerwise diagnostic currently supports Qwen3 only")
    hf = (
        AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, attn_implementation="eager")
        .cuda()
        .eval()
    )
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        model = build_model(config).cuda().eval()
    finally:
        torch.set_default_dtype(old_dtype)
    load_weights_from_checkpoint(model, model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    pattern = tokenizer.encode(
        "Paged KV caches avoid copying existing keys and values. ", add_special_tokens=False
    )
    cases = []
    for length in lengths:
        tokens = (pattern * ((length + len(pattern) - 1) // len(pattern)))[:length]
        ids = torch.tensor(tokens, device="cuda")
        positions = torch.arange(length, device="cuda")
        set_context(
            True,
            cu_seqlens_q=torch.tensor([0, length], device="cuda", dtype=torch.int32),
            max_seqlen_q=length,
            positions=positions,
        )
        captured, handles = {}, []
        for i, layer in enumerate(hf.model.layers):
            captured[i] = {}
            for name, module in (
                ("input", layer.input_layernorm),
                ("post", layer.post_attention_layernorm),
            ):
                handles.append(
                    module.register_forward_pre_hook(
                        lambda m, args, i=i, name=name: captured[i].update(
                            {name: args[0][0].detach().cpu()}
                        )
                    )
                )
            handles.append(
                layer.register_forward_hook(
                    lambda m, args, output, i=i: captured[i].update(output=output[0].detach().cpu())
                )
            )
        reference = hf(ids[None], use_cache=False, logits_to_keep=1).logits[0, -1]
        for handle in handles:
            handle.remove()
        cumulative, handles = [], []
        for i, layer in enumerate(model.model.layers):
            handles.append(
                layer.register_forward_hook(
                    lambda m, args, output, i=i: cumulative.append(
                        {
                            "layer": i,
                            **difference(output[0] + output[1], captured[i]["output"].cuda()),
                        }
                    )
                )
            )
        baseline = model.compute_logits(model(ids))[0]
        for handle in handles:
            handle.remove()
        cosine, sine = hf.model.rotary_emb(hf.model.embed_tokens(ids[None]), positions[None])
        local = []
        for i, (own, ref) in enumerate(zip(model.model.layers, hf.model.layers)):
            inputs, post = captured[i]["input"].cuda(), captured[i]["post"].cuda()
            normalized = ref.input_layernorm(inputs)
            a, b = own.self_attn, ref.self_attn
            q, k, v = [
                p(normalized).reshape(length, -1, a.head_dim)
                for p in (b.q_proj, b.k_proj, b.v_proj)
            ]
            packed = a.qkv_projection(normalized)
            expected_packed = torch.cat([t.flatten(1) for t in (q, k, v)], -1)
            nq, nk = b.q_norm(q), b.k_norm(k)
            rq, rk = apply_rotary_pos_emb(
                nq.transpose(0, 1)[None], nk.transpose(0, 1)[None], cosine, sine
            )
            rq, rk = rq[0].transpose(0, 1), rk[0].transpose(0, 1)
            oq, ok = a.rotary_emb(positions, nq, nk)
            eq, ek = RotaryEmbedding.forward.__wrapped__(a.rotary_emb, positions, nq, nk)
            gq, gk = gpu_eager_rope(a.rotary_emb, positions, nq, nk)
            cc, ss = a.rotary_emb.cos_sin_cache[positions].to(dtype).chunk(2, -1)
            attention = a.attention(rq, rk, v)
            eager = dense_attention(rq, rk, v, a.head_dim**-0.5)
            high = dense_attention(rq, rk, v, a.head_dim**-0.5, fp32=True)
            mlp_input = ref.post_attention_layernorm(post)
            gates = torch.cat([ref.mlp.gate_proj(mlp_input), ref.mlp.up_proj(mlp_input)], -1)
            activated = (
                ref.mlp.act_fn(gates[:, : gates.shape[-1] // 2]) * gates[:, gates.shape[-1] // 2 :]
            )
            local.append(
                {
                    "layer": i,
                    "input_norm": difference(own.input_layernorm(inputs), normalized),
                    "post_norm": difference(own.post_attention_layernorm(post), mlp_input),
                    "packed_qkv": difference(packed, expected_packed),
                    "packed_qkv_weights_equal": torch.equal(
                        a.qkv_projection.weight,
                        torch.cat([b.q_proj.weight, b.k_proj.weight, b.v_proj.weight], 0),
                    ),
                    "q_norm": difference(a.q_norm(q), nq),
                    "k_norm": difference(a.k_norm(k), nk),
                    "rope_q": difference(oq, rq),
                    "rope_k": difference(ok, rk),
                    "eager_rope_q": difference(eq, rq),
                    "eager_rope_k": difference(ek, rk),
                    "gpu_eager_rope_q": difference(gq, rq),
                    "gpu_eager_rope_k": difference(gk, rk),
                    "cos_cache": difference(cc, cosine[0, :, : a.head_dim // 2]),
                    "sin_cache": difference(ss, sine[0, :, : a.head_dim // 2]),
                    "triton_vs_eager_attention": difference(attention, eager),
                    "triton_vs_fp32_attention": difference(attention, high),
                    "eager_vs_fp32_attention": difference(eager, high),
                    "packed_gate_up": difference(own.mlp.gate_up(mlp_input), gates),
                    "packed_gate_up_weights_equal": torch.equal(
                        own.mlp.gate_up.weight,
                        torch.cat([ref.mlp.gate_proj.weight, ref.mlp.up_proj.weight], 0),
                    ),
                    "activation": difference(own.mlp.activation(gates), activated),
                    "mlp": difference(own.mlp(mlp_input), ref.mlp(mlp_input)),
                }
            )
        norm_probe = None
        for row in local:
            if row["q_norm"]["max_abs"]:
                index = row["layer"]
                inputs = captured[index]["input"].cuda()
                ref = hf.model.layers[index]
                q = ref.self_attn.q_proj(ref.input_layernorm(inputs)).reshape(
                    length, -1, config["head_dim"]
                )
                norm_probe = {
                    "layer": index,
                    "model_dtype": row["q_norm"],
                    "fp32_output": difference(
                        model.model.layers[index].self_attn.q_norm(q.float()),
                        ref.self_attn.q_norm(q.float()),
                    ),
                }
                break
        ablations = {"optimized": logit_difference(baseline, reference)}
        variants = {
            "eager_attention_only": [Attention],
            "eager_elementwise_only": [RMSNorm, RotaryEmbedding, SiluAndMul],
            "all_eager": list(EAGER),
            **{
                f"all_eager_except_{label}": [cls for cls in EAGER if cls != keep]
                for label, keep in (
                    ("norm", RMSNorm),
                    ("rope", RotaryEmbedding),
                    ("activation", SiluAndMul),
                    ("packed_projections", MergedColumnParallelLinear),
                    ("attention", Attention),
                )
            },
        }
        for label, classes in variants.items():
            with arithmetic(model, classes):
                ablations[label] = logit_difference(model.compute_logits(model(ids))[0], reference)
        cases.append(
            {
                "prompt_tokens": length,
                "cumulative_layers": cumulative,
                "norm_precision_probe": norm_probe,
                "identical_input_operators": local,
                "ablations": ablations,
            }
        )
        print(
            f"layerwise {dtype} length={length}: "
            f"optimized={ablations['optimized']['max_abs']:.6g}, "
            f"all_eager={ablations['all_eager']['max_abs']:.6g}",
            flush=True,
        )
    reset_context()
    return {"cases": cases, "scope": "single full-prefill logit; no cache in this stage"}


def cached(model, dtype, max_tokens):
    from benchmarks.validate_reference import validate

    modes = ("full", "chunked", "prefix", "preempt")
    result = {}
    for label in ("optimized", "all_eager"):
        with ExitStack() as stack:
            if label == "all_eager":
                for cls, forward in EAGER.items():
                    stack.enter_context(patch.object(cls, "forward", forward))
            result[label] = validate(
                model, dtype=dtype, suite="extended", modes=modes, max_tokens=max_tokens
            )
        print(f"cached {dtype} {label}: passed={result[label]['passed']}", flush=True)
    return result


def linear_by_sequence(x, weight, bias=None):
    context = get_context()
    if context.is_prefill:
        bounds = context.cu_seqlens_q.tolist()
        chunks = [x[a:b] for a, b in zip(bounds, bounds[1:])]
    else:
        chunks = x.split(1, 0)
    return torch.cat([torch.nn.functional.linear(chunk, weight, bias) for chunk in chunks], 0)


def unbatched_linear(self, x):
    if self.tp_size != 1:
        raise ValueError("Diagnostic arithmetic currently supports one GPU only")
    return linear_by_sequence(x, self.weight, self.bias)


def unbatched_projections(self, x):
    sizes = [width // self.tp_size for width in self.output_sizes]
    weights = self.weight.split(sizes, 0)
    biases = self.bias.split(sizes, 0) if self.bias is not None else [None] * len(sizes)
    return torch.cat([linear_by_sequence(x, w, b) for w, b in zip(weights, biases)], -1)


def unbatched_head(self, x):
    context = get_context()
    if context.logit_indices is not None:
        x = x[context.logit_indices].contiguous()
    elif context.is_prefill:
        x = x[context.cu_seqlens_q[1:] - 1].contiguous()
    return torch.cat([torch.nn.functional.linear(row, self.weight) for row in x.split(1, 0)], 0)


def reference_shaped_norm(self, x, residual=None):
    # A fused/packed query batch can select a different CUDA reduction layout.
    # Match HF's [1, query_tokens, ...] tensor shape, separately per request.
    if residual is not None:
        residual = x + residual
        x = residual
    context = get_context()
    bounds = context.cu_seqlens_q.tolist() if context.is_prefill else list(range(len(x) + 1))
    outputs = []
    for start, end in zip(bounds, bounds[1:]):
        values = x[start:end][None].float()
        variance = values.pow(2).mean(-1, keepdim=True)
        normalized = values * torch.rsqrt(variance + self.eps)
        outputs.append((self.weight * normalized.to(x.dtype))[0])
    result = torch.cat(outputs, 0)
    return (result, residual) if residual is not None else result


def native_activation(self, x):
    gate, up = x.chunk(2, -1)
    return torch.nn.functional.silu(gate) * up


@torch.inference_mode()
def scheduled_reference(model_path, dtype, max_tokens):
    """HF follows each actual query fragment; retain actual paged storage/scheduler.

    Counterfactual engine math is eager and per request, including LM head,
    reference-shaped RMSNorm and native model-dtype SiLU.
    These reference histories differ from the original full-prefill reference:
    passing here does not turn the original strict matrix green.
    """
    from benchmarks.validate_reference import TOLERANCES, prompt_cases
    from myvllm import LLM, SamplingParams

    hf = (
        AutoModelForCausalLM.from_pretrained(
            model_path, dtype=getattr(torch, dtype), attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    prompts = prompt_cases(tokenizer, "extended", 2048, max_tokens, 16)
    reports = []
    forwards = EAGER | {
        RMSNorm: reference_shaped_norm,
        SiluAndMul: native_activation,
        MergedColumnParallelLinear: unbatched_projections,
        LinearBase: unbatched_linear,
        RowParallelLinear: unbatched_linear,
        ParallelLMHead: unbatched_head,
    }
    with ExitStack() as stack:
        for cls, forward in forwards.items():
            stack.enter_context(patch.object(cls, "forward", forward))
        for mode in ("full", "chunked"):
            config = dict(
                model_name_or_path=model_path,
                dtype=dtype,
                max_model_length=2048,
                max_num_batched_tokens=2048 if mode == "full" else 32,
                max_num_sequences=len(prompts),
                block_size=16,
                max_cached_blocks=sum(math.ceil((len(p) + max_tokens) / 16) for p in prompts),
                enable_chunked_prefill=mode != "full",
                enforce_eager=True,
            )
            with LLM(config) as engine:
                runner = engine.model_runner
                original_run, original_model, original_sampler = (
                    runner.run,
                    runner.run_model,
                    runner.sampler,
                )
                current, next_tokens, rows, hidden_rows, own_hidden = [], [], [], [], []
                caches = {}
                hook = runner.model.model.register_forward_hook(
                    lambda m, args, output: own_hidden.append(output.detach().clone())
                )

                def capture_run(seqs, is_prefill, **kwargs):
                    current[:] = seqs
                    return original_run(seqs, is_prefill, **kwargs)

                def capture_model(inputs, is_prefill):
                    own_hidden.clear()
                    output = original_model(inputs, is_prefill)
                    context = get_context()
                    bounds = (
                        context.cu_seqlens_q.tolist()
                        if context.is_prefill
                        else list(range(len(inputs) + 1))
                    )
                    next_tokens.clear()
                    row = 0
                    for seq, (start, end) in zip(current, zip(bounds, bounds[1:])):
                        position = int(context.positions[start])
                        cache = caches.get(seq.seq_id) if position else None
                        if cache is not None and cache.get_seq_length() != position:
                            raise RuntimeError(
                                "Reference cache length disagrees with engine positions"
                            )
                        ref = hf(
                            inputs[start:end][None],
                            past_key_values=cache,
                            use_cache=True,
                            logits_to_keep=1,
                            output_hidden_states=True,
                        )
                        caches[seq.seq_id] = ref.past_key_values
                        hidden_rows.append(
                            {
                                "seq": seq.seq_id,
                                "position": position,
                                "query_tokens": end - start,
                                **difference(own_hidden[0][start:end], ref.hidden_states[-1][0]),
                            }
                        )
                        if seq.num_cached_tokens + (end - start) == len(seq):
                            actual, expected = output[row].float(), ref.logits[0, -1].float()
                            row += 1
                            rows.append(
                                {
                                    "seq": seq.seq_id,
                                    "prompt_tokens": seq.num_prompt_tokens,
                                    "step": seq.num_completion_tokens,
                                    "position": position,
                                    "query_tokens": end - start,
                                    "aligned": torch.allclose(
                                        actual,
                                        expected,
                                        atol=TOLERANCES[dtype][0],
                                        rtol=TOLERANCES[dtype][1],
                                    ),
                                    **logit_difference(actual, expected),
                                }
                            )
                            next_tokens.append(int(expected.argmax()))
                    if output is not None and row != len(output):
                        raise RuntimeError("Reference rows disagree with sampled engine rows")
                    return output

                try:
                    runner.run, runner.run_model = capture_run, capture_model
                    runner.sampler = lambda logits, temperature, **kwargs: torch.tensor(
                        next_tokens, device=logits.device
                    )
                    engine.generate(
                        prompts,
                        SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True),
                    )
                    reports.append(
                        {
                            "mode": mode,
                            "rows": rows,
                            "hidden_rows": hidden_rows,
                            "kv_released": all(
                                block.ref_count == 0
                                for block in engine.scheduler.block_manager.blocks
                            ),
                            "passed": len(rows) == len(prompts) * max_tokens
                            and all(row["aligned"] for row in rows),
                            "engine_config": config,
                        }
                    )
                    print(
                        f"scheduled {dtype} {mode}: passed={reports[-1]['passed']}; "
                        f"max_error={max(row['max_abs'] for row in rows):.6g}",
                        flush=True,
                    )
                finally:
                    hook.remove()
                    runner.run, runner.run_model, runner.sampler = (
                        original_run,
                        original_model,
                        original_sampler,
                    )
            caches.clear()
            gc.collect()
            torch.cuda.empty_cache()
    return {
        "reports": reports,
        "scope": "reference follows actual full/chunk query schedule, teacher-forces its own tokens; eager per-request engine; CUDA Graph/prefix/preemption not covered here",
    }


@torch.inference_mode()
def fma_probe(dtype):
    """Recompile the actual Inductor-generated RoPE kernel with only FMA changed.

    Uses private PyTorch diagnostics, pinned by the environment metadata. No
    cache filename assumptions; full source/PTX are temporary, small evidence is
    retained in JSON. This stage does not patch global compiler configuration.
    """
    from torch._inductor import config
    from torch._inductor.utils import run_and_get_code

    torch.manual_seed(42)
    rope = RotaryEmbedding(1_000_000, 128, 2048).cuda()
    q = torch.randn(33, 16, 128, device="cuda", dtype=dtype) * 4
    k = torch.randn(33, 8, 128, device="cuda", dtype=dtype) * 4
    positions = torch.arange(33, device="cuda")
    with config.patch({"fx_graph_cache": False}):
        (compiled, _), codes = run_and_get_code(lambda: rope(positions, q, k))
    expected, _ = RotaryEmbedding.forward.__wrapped__(rope, positions, q, k)
    if not codes:
        raise RuntimeError("Could not capture generated RoPE source")
    result = {"compiled_vs_eager": difference(compiled, expected)}
    with tempfile.TemporaryDirectory(prefix="minivllm-rope-fma-") as directory:
        source = codes[-1]
        namespace = {"__file__": str(Path(directory) / "generated.py"), "__name__": "diagnostic"}
        exec(compile(source, namespace["__file__"], "exec"), namespace)
        kernels = [
            value
            for name, value in namespace.items()
            if name.startswith("triton_") and hasattr(value, "fn")
        ]
        fn = kernels[0].fn
        result["generated_source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
        for fusion in (True, False):
            output = torch.empty_like(q)
            binary = fn[((q.numel() + 255) // 256,)](
                q,
                positions,
                rope.cos_sin_cache,
                output,
                q.numel(),
                256,
                enable_fp_fusion=fusion,
            )
            ptx = binary.asm["ptx"]
            result[str(fusion)] = {
                **difference(output, expected),
                "ptx_fma_instructions": [
                    line.strip() for line in ptx.splitlines() if "fma.rn" in line
                ][:8],
                "ptx_sha256": hashlib.sha256(ptx.encode()).hexdigest(),
            }
    print(
        f"fma {dtype}: enabled={result['True']['max_abs']}, disabled={result['False']['max_abs']}",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], required=True)
    parser.add_argument(
        "--stage", choices=["layerwise", "cached", "fma", "scheduled"], required=True
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=[31, 33, 65, 1024])
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no diagnosis was run")
    if not 1 <= args.max_tokens <= 64:
        parser.error("max-tokens must be in [1, 64]")
    if any(n < 1 or n > 2048 for n in args.lengths):
        parser.error("lengths must be in [1, 2048]")
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.stage == "layerwise":
        data = layerwise(args.model, getattr(torch, args.dtype), args.lengths)
    elif args.stage == "cached":
        data = cached(args.model, args.dtype, args.max_tokens)
    elif args.stage == "scheduled":
        data = scheduled_reference(args.model, args.dtype, args.max_tokens)
    else:
        data = fma_probe(getattr(torch, args.dtype))
    save_report(
        args.output,
        experiment_report(
            {"stage": args.stage, "dtype": args.dtype, "data": data},
            model=args.model,
            engine_config={"dtype": args.dtype},
            workload=(
                {"lengths": args.lengths, "logit_rows_per_case": 1}
                if args.stage == "layerwise"
                else {"suite": "extended", "generated_tokens": args.max_tokens}
                if args.stage in {"cached", "scheduled"}
                else {"seed": 42, "tokens": 33, "q_heads": 16, "kv_heads": 8, "head_dim": 128}
            ),
            measurement={"kind": "causal_precision_diagnosis", "performance_claim": False},
        ),
    )


if __name__ == "__main__":
    main()
