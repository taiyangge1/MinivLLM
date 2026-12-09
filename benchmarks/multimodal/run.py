"""Separate HF-reference/native single-image validation and warm performance.

Run reference and native in separate processes: no double model residency on 8GB.
Synthetic fixtures check engineering correctness, not general VQA/OCR quality.
"""

import argparse
import hashlib
import importlib.metadata
import json
import statistics
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM, MultimodalRequest
from myvllm.multimodal.inputs import load_processor, processor_inputs
from myvllm.utils.context import reset_context
from myvllm.utils.experiment import ROOT, experiment_report, save_report

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()


def tensor_sha(value):
    return hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()


def cases():
    manifest = json.loads((HERE / "data/manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if sha(HERE / "data" / name) != digest:
            raise ValueError(f"Changed multimodal fixture {name}")
    return json.loads((HERE / "data/cases.json").read_text())


def request(row):
    return MultimodalRequest(row["text"], HERE / "data" / row["image"] if row["image"] else None)


def input_identity(inputs):
    return {
        name: dict(shape=list(value.shape), dtype=str(value.dtype), sha256=tensor_sha(value))
        for name, value in inputs.items()
        if isinstance(value, torch.Tensor)
    }


def summary(trials):
    return {
        key: dict(
            median=statistics.median(t[key] for t in trials),
            min=min(t[key] for t in trials),
            max=max(t[key] for t in trials),
        )
        for key in ["seconds", "tokens_per_second", "peak_allocated_bytes"]
    }


@torch.inference_mode()
def reference(policy, work):
    from transformers import GenerationConfig, Qwen3VLForConditionalGeneration
    from transformers.models.qwen3_vl import modeling_qwen3_vl

    model_path = ROOT / policy["model"]
    torch.cuda.reset_peak_memory_stats()
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.float16,
            local_files_only=True,
            attn_implementation=policy["reference"]["text_attention"],
        )
        .to("cuda")
        .eval()
    )
    model.visual.config._attn_implementation = "sdpa"
    load_peak = torch.cuda.max_memory_allocated()
    processor = load_processor(
        model_path, policy["engine"]["min_image_pixels"], policy["engine"]["max_image_pixels"]
    )
    rows = []
    for row in cases():
        raw = processor_inputs(processor, request(row))
        inputs = {k: v.to("cuda") for k, v in raw.items()}
        captured = {}
        handles = []

        def vision_hook(module, args, output):
            captured["image_embeds"] = output[0].cpu().contiguous()
            for i, feature in enumerate(output[1]):
                captured[f"deepstack_{i}"] = feature.cpu().contiguous()

        if row["image"]:
            handles.append(model.visual.register_forward_hook(vision_hook))
        original_deep = model.language_model._deepstack_process
        deep_index = [0]

        def trace_deep(hidden, mask, visual):
            result = original_deep(hidden, mask, visual)
            captured[f"layer_{deep_index[0]}"] = result[0].cpu().contiguous()
            deep_index[0] += 1
            return result

        model.language_model._deepstack_process = trace_deep

        def layer_hook(index):
            def hook(module, args, output):
                captured[f"layer_{index}"] = output[0].cpu().contiguous()

            return hook

        for i in [13, 27] if row["image"] else [0, 1, 2, 13, 27]:
            handles.append(model.language_model.layers[i].register_forward_hook(layer_hook(i)))
        handles.append(
            model.language_model.norm.register_forward_hook(
                lambda m, a, o: captured.update(final=o[0].cpu().contiguous())
            )
        )
        try:
            output = model(**inputs, use_cache=True, logits_to_keep=1)
        finally:
            for handle in handles:
                handle.remove()
            model.language_model._deepstack_process = original_deep
        logits = [output.logits[0, -1].float().cpu()]
        positions, delta = model.model.get_rope_index(
            raw["input_ids"], image_grid_thw=raw.get("image_grid_thw")
        )
        captured["positions"] = positions[:, 0].contiguous()
        captured["delta"] = delta.cpu().contiguous()
        embedding = model.get_input_embeddings()(inputs["input_ids"])[0].cpu()
        if row["image"]:
            embedding[raw["input_ids"][0] == model.config.image_token_id] = captured["image_embeds"]
        captured["embedding"] = embedding.contiguous()
        tokens, past = [], output.past_key_values
        for step in range(policy["validation"]["teacher_forced_steps"]):
            token = int(logits[-1].argmax())
            tokens.append(token)
            output = model(
                input_ids=torch.tensor([[token]], device="cuda"),
                past_key_values=past,
                attention_mask=torch.ones((1, raw["input_ids"].numel() + step + 1), device="cuda"),
                cache_position=torch.tensor([raw["input_ids"].numel() + step], device="cuda"),
                use_cache=True,
                logits_to_keep=1,
            )
            logits.append(output.logits[0, -1].float().cpu())
            past = output.past_key_values
        captured["logits"] = torch.stack(logits).contiguous()
        captured["teacher_tokens"] = torch.tensor(tokens)
        save_file(captured, work / f"{row['id']}-reference.safetensors")
        del output, past
        captured.clear()
        generation = GenerationConfig.from_pretrained(model_path, local_files_only=True)
        generation.do_sample = False
        generation.temperature, generation.top_p, generation.top_k = 1.0, 1.0, 50
        generation.eos_token_id = None  # fixed output length, not EOS suppression of logits
        generation.max_new_tokens = policy["performance"]["generation_tokens"]
        trials, generated = [], None
        deterministic_tokens = None
        for i in range(policy["performance"]["warmup_runs"] + policy["performance"]["repeats"]):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            timed_raw = processor_inputs(processor, request(row))
            timed_inputs = {k: v.to("cuda") for k, v in timed_raw.items()}
            generated = model.generate(
                **timed_inputs,
                generation_config=generation,
                do_sample=False,
                eos_token_id=None,
                use_model_defaults=False,
            )
            completed = generated[0, inputs["input_ids"].shape[1] :].tolist()
            processor.tokenizer.decode(completed, skip_special_tokens=True)
            if deterministic_tokens is None:
                deterministic_tokens = completed
            assert completed == deterministic_tokens, "HF greedy generation changed between repeats"
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            if i >= policy["performance"]["warmup_runs"]:
                count = len(completed)
                assert count == policy["performance"]["generation_tokens"]
                trials.append(
                    dict(
                        seconds=seconds,
                        tokens_per_second=count / seconds,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    )
                )
        generated = generated[0, inputs["input_ids"].shape[1] :].tolist()
        rows.append(
            dict(
                id=row["id"],
                inputs=input_identity(raw),
                teacher_tokens=tokens,
                generation_tokens=generated,
                text=processor.tokenizer.decode(generated, skip_special_tokens=True),
                trials=trials,
                summary=summary(trials),
                reference_file_sha256=sha(work / f"{row['id']}-reference.safetensors"),
            )
        )
        print("REFERENCE", row["id"], rows[-1]["text"], flush=True)
    return dict(
        results=rows,
        checkpoint_load_peak_bytes=load_peak,
        hf_source_sha256=sha(modeling_qwen3_vl.__file__),
    )


def errors(actual, expected):
    a, b = actual.float().cpu(), expected.float().cpu()
    if a.shape != b.shape or not torch.isfinite(a).all():
        raise AssertionError((a.shape, b.shape, "nonfinite or incompatible output"))
    return dict(
        relative_l2=float((a - b).norm() / b.norm().clamp_min(1e-12)),
        max_abs=float((a - b).abs().max()),
        bitwise_equal=torch.equal(actual.cpu(), expected),
    )


@torch.inference_mode()
def native(policy, work, eager):
    refs = json.loads((work / "reference.json").read_text())
    rows = []
    # Frozen v2 checks require the original visual rounding/packing paths.
    options = dict(vision_patch_backend="gemv", optimize_inputs=False) | policy["engine"]
    with MultimodalLLM(ROOT / policy["model"], **options, enforce_eager=eager) as engine:
        for row in cases():
            baseline = next(x for x in refs["results"] if x["id"] == row["id"])
            path = work / f"{row['id']}-reference.safetensors"
            assert sha(path) == baseline["reference_file_sha256"]
            ref = load_file(path)
            raw = processor_inputs(engine.processor, request(row))
            assert input_identity(raw) == baseline["inputs"]
            engine.add_request(
                request(row), SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
            )
            runner, seq = engine.runner, engine.active
            prepared = runner.prepared
            feature_errors = {}
            assert torch.equal(prepared["positions"].cpu(), ref["positions"])
            assert runner.decode_delta == ref["delta"].item()
            if row["image"]:
                feature_errors["image_embeds"] = errors(
                    prepared["image_embeds"], ref["image_embeds"]
                )
                for i, value in enumerate(prepared["deepstack"]):
                    feature_errors[f"deepstack_{i}"] = errors(value, ref[f"deepstack_{i}"])
                if policy["validation"].get("require_visual_features_bitwise", True):
                    assert all(x["bitwise_equal"] for x in feature_errors.values())
                else:
                    assert all(
                        x["relative_l2"] <= policy["validation"]["relative_l2_budget"]
                        for x in feature_errors.values()
                    ), feature_errors
            scheduled, prefill = engine.scheduler.schedule()
            assert prefill and scheduled == [seq]
            ids = runner.prepare_prefill(scheduled)
            trace = {}
            try:
                hidden = runner.model(
                    ids,
                    inputs_embeds=prepared["inputs_embeds"],
                    visual_indices=prepared["visual_indices"],
                    deepstack=prepared["deepstack"],
                    trace=trace,
                )
                logits = [runner.model.compute_logits(hidden)[0].float().cpu()]
                hidden_errors = {name: errors(value, ref[name]) for name, value in trace.items()}
                assert all(
                    x["relative_l2"] <= policy["validation"]["relative_l2_budget"]
                    for x in hidden_errors.values()
                ), hidden_errors
            finally:
                reset_context()
            runner.prepared = None
            # Commit the common reference token, not native's prediction, to compare
            # every subsequent logit on exactly the same accepted token history.
            engine.scheduler.postprocess(scheduled, [int(ref["teacher_tokens"][0])])
            for step in range(policy["validation"]["teacher_forced_steps"]):
                scheduled, prefill = engine.scheduler.schedule()
                assert not prefill
                try:
                    ids = runner.prepare_decode(scheduled)
                    logits.append(runner.run_model(ids, False)[0].float().cpu())
                finally:
                    reset_context()
                if step + 1 < len(ref["teacher_tokens"]):
                    token = int(ref["teacher_tokens"][step + 1])
                else:
                    token = int(ref["logits"][-1].argmax())
                engine.scheduler.postprocess(scheduled, [token])
            actual = torch.stack(logits)
            logit_errors = [errors(a, b) for a, b in zip(actual, ref["logits"])]
            assert all(
                x["relative_l2"] <= policy["validation"]["relative_l2_budget"] for x in logit_errors
            ), logit_errors
            matches = torch.equal(actual.argmax(-1), ref["logits"].argmax(-1))
            assert matches, "Fixed-history argmax mismatch"
            engine.cancel(seq.seq_id)
            del hidden, trace, prepared
            trials = []
            result = None
            for i in range(policy["performance"]["warmup_runs"] + policy["performance"]["repeats"]):
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = engine.generate(
                    request(row),
                    SamplingParams(
                        temperature=0,
                        max_tokens=policy["performance"]["generation_tokens"],
                        ignore_eos=True,
                    ),
                )
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                if i >= policy["performance"]["warmup_runs"]:
                    trials.append(
                        dict(
                            seconds=seconds,
                            tokens_per_second=len(result["token_ids"]) / seconds,
                            peak_allocated_bytes=max(
                                result["metrics"]["peak_allocated_bytes"],
                                result["metrics"]["vision_peak_allocated_bytes"],
                            ),
                            stages=result["metrics"],
                        )
                    )
            assert result["token_ids"] == baseline["generation_tokens"], (
                "Greedy generation mismatch"
            )
            assert all(b.ref_count == 0 for b in engine.scheduler.block_manager.blocks)
            rows.append(
                dict(
                    id=row["id"],
                    inputs=input_identity(raw),
                    feature_errors=feature_errors,
                    hidden_errors=hidden_errors,
                    logit_errors=logit_errors,
                    fixed_history_argmax_equal=matches,
                    positions_equal=True,
                    generation_equal=True,
                    generation_tokens=result["token_ids"],
                    text=result["text"],
                    trials=trials,
                    summary=summary(trials),
                )
            )
            print(
                "NATIVE",
                "eager" if eager else "graph",
                row["id"],
                max(x["relative_l2"] for x in logit_errors),
                result["text"],
                flush=True,
            )
        memory = engine.runner.memory_profile.copy()
        replay_count = engine.runner.graph_replays
    return dict(results=rows, memory_profile=memory, graph_replays=replay_count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["reference", "eager", "graph"], required=True)
    p.add_argument("--config", type=Path, default=HERE / "config.json")
    p.add_argument("--work-dir", type=Path, required=True)
    args = p.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    policy = json.loads(args.config.read_text())
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.mode == "reference":
        data = reference(policy, args.work_dir)
    else:
        data = native(policy, args.work_dir, args.mode == "eager")
    report = experiment_report(
        data,
        model=ROOT / policy["model"],
        engine_config=policy["engine"],
        workload=dict(
            protocol=policy["protocol"],
            cases_sha256=sha(HERE / "data/cases.json"),
            manifest_sha256=sha(HERE / "data/manifest.json"),
            synthetic_engineering_only=True,
        ),
        measurement=dict(
            policy=policy,
            mode=args.mode,
            includes_initialization=False,
            timing="both: processor+vision+prefill+decode, synchronized completed output",
            hf_native_timing_boundary_equal=True,
            gpu_clocks_locked=False,
            performance_speedup_claimed=False,
        ),
    )
    report["metadata"]["multimodal_packages"] = {
        name: importlib.metadata.version(name) for name in ("Pillow", "torchvision", "accelerate")
    }
    report["workload"]["policy_sha256"] = sha(args.config)
    save_report(args.work_dir / f"{args.mode}.json", report)


if __name__ == "__main__":
    main()
