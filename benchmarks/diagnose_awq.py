"""Diagnose local calibration objectives on whole attention/MLP teacher inputs.

No parameter search or evaluation labels. Compare FP16 HF modules with RTN and
same-artifact AWQ dense references on calibration and independent train holdout.
Only layers 0/middle/last are tested; these diagnostics are not engine throughput.
"""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from myvllm.layers.awq import scaled_input, sha256
from myvllm.layers.rtn_reference import dequantize_weight, quantize_weight
from myvllm.utils.experiment import ROOT, experiment_report, save_report, source_fingerprint


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(move(v, device) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unexpected stateful HF argument: {type(value)}")


def tensor_output(value):
    return value[0] if isinstance(value, tuple) else value


@torch.inference_mode()
def diagnose(model_path, artifact):
    begin = time.perf_counter()
    source = source_fingerprint()
    torch.manual_seed(939)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            attn_implementation="eager",
            local_files_only=True,
        )
        .eval()
        .cuda()
    )
    model.config.use_cache = False
    selected = sorted({0, len(model.model.layers) // 2, len(model.model.layers) - 1})
    modules = {
        f"model.layers.{i}.{kind}": getattr(model.model.layers[i], kind)
        for i in selected
        for kind in ("self_attn", "mlp")
    }
    features = defaultdict(list)
    active = {}
    handles = []
    for name, module in modules.items():

        def hook(mod, args, kwargs, out, key=name):
            features[key].append(
                dict(
                    **active,
                    args=move(args, "cpu"),
                    kwargs=move(kwargs, "cpu"),
                    reference=move(tensor_output(out), "cpu"),
                )
            )

        handles.append(module.register_forward_hook(hook, with_kwargs=True))
    data = ROOT / "benchmarks/data"
    datasets = {
        kind: [json.loads(line) for line in (data / file).read_text().splitlines()]
        for kind, file in [
            ("calibration", "calibration.jsonl"),
            ("holdout", "awq_validation.jsonl"),
        ]
    }
    assert not ({r["id"] for r in datasets["calibration"]} & {r["id"] for r in datasets["holdout"]})
    validation_manifest = json.loads((data / "awq_validation_manifest.json").read_text())
    assert validation_manifest["sha256"] == sha256(data / "awq_validation.jsonl")
    tokens = []
    try:
        for kind, rows in datasets.items():
            for row in rows:
                assert row["split"] == "train"
                ids = tokenizer.encode(row["text"], add_special_tokens=False, verbose=False)[:128]
                active.clear()
                active.update(collection=kind, id=row["id"], language=row["language"])
                tokens.append(dict(**active, tokens=len(ids)))
                model.model(torch.tensor([ids], device="cuda"), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    results = []
    with safe_open(artifact / "weights.safetensors", framework="pt", device="cpu") as packed_file:
        for name, module in modules.items():
            specs = (
                [
                    ("q_proj", "qkv_projection", 0),
                    ("k_proj", "qkv_projection", module.q_proj.weight.shape[0]),
                    (
                        "v_proj",
                        "qkv_projection",
                        module.q_proj.weight.shape[0] + module.k_proj.weight.shape[0],
                    ),
                    ("o_proj", "o_proj", 0),
                ]
                if name.endswith("self_attn")
                else [
                    ("gate_proj", "gate_up", 0),
                    ("up_proj", "gate_up", module.gate_proj.weight.shape[0]),
                    ("down_proj", "down_proj", 0),
                ]
            )
            for variant in ("rtn4", "awq4"):
                original = []
                rebuilt = {}
                try:
                    for linear_name, packed_name, start in specs:
                        linear = getattr(module, linear_name)
                        if variant == "rtn4":
                            p, s = quantize_weight(linear.weight)
                            dense = dequantize_weight(p, s, linear.weight.shape[1])
                            inverse = None
                        else:
                            key = name + "." + packed_name
                            if key not in rebuilt:
                                p = packed_file.get_tensor(key + ".qweight").cuda()
                                s = packed_file.get_tensor(key + ".weight_scales").cuda()
                                inv = packed_file.get_tensor(key + ".input_scales").cuda()
                                rebuilt[key] = (dequantize_weight(p, s, inv.numel()), inv)
                            dense, inverse = rebuilt[key]
                            dense = dense[start : start + linear.weight.shape[0]]
                        original.append((linear, linear.forward))

                        def forward(x, w=dense, inv=inverse, bias=linear.bias):
                            return F.linear(scaled_input(x, inv) if inv is not None else x, w, bias)

                        linear.forward = forward
                    for record in features[name]:
                        args = move(record["args"], "cuda")
                        kwargs = move(record["kwargs"], "cuda")
                        reference = record["reference"].cuda().float()
                        actual = tensor_output(module(*args, **kwargs)).float()
                        assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
                        error = (actual - reference).square().sum().item()
                        denominator = reference.square().sum().item()
                        results.append(
                            dict(
                                module=name,
                                variant=variant,
                                collection=record["collection"],
                                id=record["id"],
                                language=record["language"],
                                squared_error=error,
                                reference_squared_sum=denominator,
                                elements=reference.numel(),
                            )
                        )
                finally:
                    for linear, forward in original:
                        linear.forward = forward
            print(name, "done", flush=True)
    grouped = defaultdict(list)
    for r in results:
        grouped[(r["module"], r["variant"], r["collection"])].append(r)
    summaries = []
    for (module, variant, collection), rows in grouped.items():
        error = sum(r["squared_error"] for r in rows)
        denominator = sum(r["reference_squared_sum"] for r in rows)
        summaries.append(
            dict(
                module=module,
                variant=variant,
                collection=collection,
                examples=len(rows),
                mse=error / sum(r["elements"] for r in rows),
                relative_l2=math.sqrt(error / max(denominator, 1e-12)),
            )
        )
    assert source_fingerprint() == source
    return experiment_report(
        dict(
            results=results,
            summaries=summaries,
            selected_layers=selected,
            tokenized_samples=tokens,
            elapsed_seconds=time.perf_counter() - begin,
        ),
        model=model_path,
        workload=dict(
            calibration_sha256=sha256(data / "calibration.jsonl"),
            validation=validation_manifest,
            artifact_sha256=sha256(artifact / "weights.safetensors"),
        ),
        measurement=dict(
            teacher_inputs=True,
            whole_attention_and_mlp=True,
            original_hf_float_reference=True,
            dense_quantized_reference=True,
            scale_search=False,
            parameter_changes=False,
            limitation="Selected-layer local module error on floating teacher inputs; not full-model quality, statistical generalization proof or engine kernel error",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    save_report(a.output, diagnose(a.model, a.artifact))


if __name__ == "__main__":
    main()
