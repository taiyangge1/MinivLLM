"""Quality-only HF comparison against pinned upstream AWQ search, no packed kernel.

Upstream functions are AST-loaded unchanged except imports, supplied explicitly.
Qwen3 uses the Llama/Qwen2 topology branch; symmetric quantizer is our existing
encoding because upstream's unused symmetric branch has an unbound min_val.
"""

import argparse
import ast
import gc
import hashlib
import json
import math
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm

from myvllm.layers.awq import reconstructed, scaled_input, sha256
from myvllm.layers.rtn_reference import dequantize_weight
from myvllm.utils.experiment import (
    ROOT,
    experiment_report,
    model_identity,
    save_report,
    source_fingerprint,
)

sys.path.insert(0, str(ROOT))
from benchmarks.evaluate_quality import candidate_prediction, pair_tokens, target_windows

UPSTREAM = ROOT / "benchmarks/reference_awq"


def load_functions(filename, names, env):
    tree = ast.parse((UPSTREAM / (filename + ".py.txt")).read_text())
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    # Relative imports refer to our explicit, isolated upstream namespace.
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.ImportFrom) and node.level:
            node.level = 0
            node.module = "_minivllm_awq_reference"
    exec(compile(ast.Module(body=body, type_ignores=[]), str(UPSTREAM / filename), "exec"), env)


def official_functions(symmetric):
    env = dict(torch=torch, nn=nn, gc=gc)
    load_functions("module", {"get_op_name", "get_op_by_name", "set_op_by_name"}, env)
    load_functions("quantizer", {"pseudo_quantize_tensor"}, env)
    upstream_quantizer = env["pseudo_quantize_tensor"]
    if symmetric:

        def quantizer(w, n_bit=4, q_group_size=128, **kwargs):
            assert n_bit == 4
            shape = w.shape
            return reconstructed(w.reshape(-1, shape[-1]), q_group_size).reshape(shape)

        env["pseudo_quantize_tensor"] = quantizer
    shim = types.ModuleType("_minivllm_awq_reference")
    shim.pseudo_quantize_tensor = env["pseudo_quantize_tensor"]
    shim.get_op_by_name = env["get_op_by_name"]
    sys.modules[shim.__name__] = shim

    # Only supported model branches can match. Other upstream branches unused.
    class Unused(nn.Module):
        pass

    env.update(
        OPTDecoderLayer=Unused,
        BloomBlock=Unused,
        BloomGelu=Unused,
        GELUActivation=Unused,
        ScaledActivation=Unused,
        LlamaDecoderLayer=LlamaDecoderLayer,
        LlamaRMSNorm=LlamaRMSNorm,
        Qwen2DecoderLayer=Qwen3DecoderLayer,
        Qwen2RMSNorm=Qwen3RMSNorm,
    )
    load_functions(
        "auto_scale",
        {
            "get_act_scale",
            "auto_scale_block",
            "apply_scale",
            "scale_ln_fcs",
            "scale_fc_fc",
            "scale_gelu_fc",
        },
        env,
    )
    load_functions("auto_clip", {"auto_clip_layer", "apply_clip"}, env)
    return env, upstream_quantizer


@torch.inference_mode()
def calibrate(model, tokenizer, symmetric):
    env, _ = official_functions(symmetric)
    rows = [
        json.loads(line)
        for line in (ROOT / "benchmarks/data/calibration.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 32 and all(r["split"] == "train" for r in rows)
    ids = [tokenizer.encode(r["text"], add_special_tokens=False, verbose=False)[:128] for r in rows]
    assert all(len(x) == 128 for x in ids)
    captured = []

    def catcher(module, args, kwargs):
        captured.append((args[0].detach(), kwargs))
        raise StopIteration

    handle = model.model.layers[0].register_forward_pre_hook(catcher, with_kwargs=True)
    try:
        model.model(torch.tensor(ids, device="cuda"), use_cache=False)
    except StopIteration:
        pass
    finally:
        handle.remove()
    x, kwargs = captured[0]
    # Upstream pre_quant forwards each original block before editing it. Hence
    # subsequent blocks use float-teacher outputs, not quantized propagation.
    config = dict(zero_point=not symmetric, q_group_size=128)
    history = []
    for i, layer in enumerate(model.model.layers):
        features = {}
        handles = []
        for name, linear in layer.named_modules():
            if isinstance(linear, nn.Linear):

                def hook(mod, args, key=name, store=features):
                    store[key] = args[0].detach().cpu()

                handles.append(linear.register_forward_pre_hook(hook))
        try:
            out = layer(x, **kwargs)
            next_x = out[0] if isinstance(out, tuple) else out
        finally:
            for h in handles:
                h.remove()
        scales = env["auto_scale_block"](layer, dict(kwargs), 4, config, features)
        env["apply_scale"](layer, scales, features)
        layer.cuda()
        scale_only = layer(x, **kwargs)
        scale_only = scale_only[0] if isinstance(scale_only, tuple) else scale_only
        assert torch.isfinite(scale_only).all()
        scale_l2 = float(
            (scale_only.float() - next_x.float()).norm() / next_x.float().norm().clamp_min(1e-12)
        )
        del scale_only
        clips = []
        for name, linear in layer.named_modules():
            if not isinstance(linear, nn.Linear) or any(
                s in name for s in ["q_", "k_", "query", "key", "Wqkv"]
            ):
                continue
            # Same 64 clipping rows as local calibration; bound peak workspace.
            # Official step-sampling, 20-grid/0.5 shrink => ten candidates.
            bound = env["auto_clip_layer"](
                linear.weight, features[name], 4, config, n_sample_token=64
            )
            clips.append((name, bound.cpu()))
        env["apply_clip"](layer, clips)
        layer.cuda()
        for linear in layer.modules():
            if isinstance(linear, nn.Linear):
                linear.weight.copy_(env["pseudo_quantize_tensor"](linear.weight, n_bit=4, **config))
                assert torch.isfinite(linear.weight).all()
        history.append(
            dict(
                layer=i,
                scale_only_relative_l2=scale_l2,
                scales=[
                    dict(
                        producer=p,
                        consumers=list(ns),
                        min=float(s.min()),
                        max=float(s.max()),
                        sha256=hashlib.sha256(s.numpy().tobytes()).hexdigest(),
                    )
                    for p, ns, s in scales
                ],
                clipped=[n for n, _ in clips],
            )
        )
        x = next_x
        del features, out
        print(f"calibration {i + 1}/{len(model.model.layers)}", flush=True)
    return dict(
        history=history,
        token_ids=ids,
        calibration_sha256=sha256(ROOT / "benchmarks/data/calibration.jsonl"),
    )


@torch.no_grad()
def install_local(model, artifact):
    with safe_open(str(artifact / "weights.safetensors"), framework="pt", device="cpu") as f:
        for i, layer in enumerate(model.model.layers):
            for kind, specs in [
                (
                    "self_attn",
                    [("qkv_projection", ["q_proj", "k_proj", "v_proj"]), ("o_proj", ["o_proj"])],
                ),
                ("mlp", [("gate_up", ["gate_proj", "up_proj"]), ("down_proj", ["down_proj"])]),
            ]:
                module = getattr(layer, kind)
                for packed, names in specs:
                    key = f"model.layers.{i}.{kind}.{packed}"
                    inv = f.get_tensor(key + ".input_scales").cuda()
                    dense = dequantize_weight(
                        f.get_tensor(key + ".qweight").cuda(),
                        f.get_tensor(key + ".weight_scales").cuda(),
                        inv.numel(),
                    )
                    offset = 0
                    for name in names:
                        linear = getattr(module, name)
                        weight = dense[offset : offset + linear.out_features].clone()
                        offset += linear.out_features
                        linear.weight.copy_(weight)

                        def scale(mod, args, inverse=inv):
                            return (scaled_input(args[0], inverse),)

                        linear.register_forward_pre_hook(scale)


@torch.inference_mode()
def score(model, tokenizer, policy, rows=None):
    def window(tokens, first):
        ids = torch.tensor([tokens], device="cuda")
        hidden = model.model(ids, use_cache=False).last_hidden_state[0]
        total = 0.0
        for start in range(first, len(tokens), policy["logit_batch"]):
            end = min(start + policy["logit_batch"], len(tokens))
            logits = model.lm_head(hidden[start - 1 : end - 1]).float()
            lp = logits.log_softmax(-1)
            value = -lp.gather(1, ids[0, start:end, None]).double().sum().item()
            assert math.isfinite(value)
            total += value
        return dict(tokens=len(tokens) - first, nll=total)

    if rows is None:
        rows = [
            json.loads(line)
            for line in (ROOT / "benchmarks/data/evaluation.jsonl").read_text().splitlines()
        ]
    results = dict(wikitext2=[], cmrc_context=[], cmrc_answer=[], arc=[])
    for index, row in enumerate(rows):
        if row["task"] in ("language_modeling", "extractive_qa"):
            key = "wikitext2" if row["task"] == "language_modeling" else "cmrc_context"
            ids = tokenizer.encode(
                row["text"] if key == "wikitext2" else row["context"],
                add_special_tokens=False,
                verbose=False,
            )
            parts = [
                window(ids[a:b], first)
                for a, b, first in target_windows(len(ids), policy["window"], policy["stride"])
            ]
            result = dict(
                id=row["id"],
                tokens=sum(p["tokens"] for p in parts),
                nll=sum(p["nll"] for p in parts),
            )
            assert result["tokens"] == len(ids) - 1
            results[key].append(result)
            if key == "cmrc_context":
                tokens, first = pair_tokens(
                    tokenizer, policy["cmrc_template"].format(**row), row["answers"][0]["text"]
                )
                assert len(tokens) <= policy["conditional_max_length"]
                results["cmrc_answer"].append(dict(id=row["id"], **window(tokens, first)))
        else:
            options = []
            for label, text in zip(row["choices"]["label"], row["choices"]["text"]):
                tokens, first = pair_tokens(
                    tokenizer,
                    policy["arc_template"].format(**row),
                    policy["arc_continuation_prefix"] + text,
                )
                assert len(tokens) <= policy["conditional_max_length"]
                options.append(dict(label=label, **window(tokens, first)))
            predictions = {}
            for normalized in (False, True):
                pred = candidate_prediction(
                    [-o["nll"] for o in options], [o["tokens"] for o in options], normalized
                )
                predictions["normalized" if normalized else "raw"] = options[pred]["label"]
            results["arc"].append(
                dict(
                    id=row["id"], answer=row["answer_key"], predictions=predictions, options=options
                )
            )
        if index % 16 == 0:
            print(f"quality {index + 1}/{len(rows)}", flush=True)
    summary = {}
    for k in ["wikitext2", "cmrc_context", "cmrc_answer"]:
        n = sum(r["tokens"] for r in results[k])
        loss = sum(r["nll"] for r in results[k])
        summary[k] = dict(tokens=n, nll=loss, perplexity=math.exp(loss / n))
    summary["arc"] = {
        tag: sum(r["predictions"][tag] == r["answer"] for r in results["arc"])
        for tag in ["raw", "normalized"]
    }
    summary["arc"]["questions"] = len(results["arc"])
    return dict(summary=summary, per_sample=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=["qwen3", "tinyllama"])
    p.add_argument(
        "--variant", required=True, choices=["float", "local", "official_sym", "official_asym"]
    )
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    config = json.loads((ROOT / "benchmarks/awq_config.json").read_text())
    spec = next(m for m in config["models"] if m["name"] == args.model)
    identity = model_identity(spec["path"])
    for field in ("weight_manifest_sha256", "metadata_sha256"):
        assert identity[field] == spec[field], f"Pinned model mismatch: {field}"
    upstream_hashes = {f.name: sha256(f) for f in UPSTREAM.iterdir() if f.is_file()}
    artifact = ROOT / spec["awq_checkpoint"]
    manifest = json.loads((artifact / "calibration.json").read_text())
    artifact_hash = sha256(artifact / "weights.safetensors")
    assert artifact_hash == manifest["artifact_sha256"]
    for field in ("weight_manifest_sha256", "metadata_sha256"):
        assert manifest["model"][field] == identity[field]
    source = source_fingerprint()
    start = time.perf_counter()
    torch.manual_seed(939)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            spec["path"], dtype=torch.float16, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .cuda()
    )
    model.config.use_cache = False
    calibration = None
    if args.variant == "local":
        install_local(model, ROOT / spec["awq_checkpoint"])
    elif args.variant.startswith("official"):
        calibration = calibrate(model, tokenizer, args.variant == "official_sym")
    torch.cuda.synchronize()
    result = score(model, tokenizer, config["quality"])
    assert source == source_fingerprint()
    assert upstream_hashes == {f.name: sha256(f) for f in UPSTREAM.iterdir() if f.is_file()}
    save_report(
        args.output,
        experiment_report(
            dict(
                **result,
                variant=args.variant,
                calibration=calibration,
                elapsed_seconds=time.perf_counter() - start,
            ),
            model=spec["path"],
            workload=dict(
                policy=config["quality"],
                evaluation_sha256=sha256(ROOT / "benchmarks/data/evaluation.jsonl"),
                artifact_sha256=sha256(ROOT / spec["awq_checkpoint"] / "weights.safetensors"),
                upstream=json.loads((UPSTREAM / "upstream.json").read_text()),
                upstream_files=upstream_hashes,
            ),
            measurement=dict(
                backend="Transformers eager FP16 dense reconstructed weights",
                performance_measured=False,
                official_original_qwen3_support=False,
                clip_sample_tokens=64,
                scale_tokens_per_text=128,
                scale_texts=32,
                local_scale_samples_per_text=16,
                symmetric_quantizer="existing local packed reconstruction",
                limitation="Adapted upstream search; not original official recipe or deployable asymmetric checkpoint",
            ),
        ),
    )


if __name__ == "__main__":
    main()
