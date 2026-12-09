"""Isolate patch GEMM, scheduling and input packing on all retained VL datasets.

Sweep selects scheduling parameters using fixed-output performance only. ABBA
compares the chosen configuration on one engine with a forward/reverse order.
All paths keep the W4-prefill experiment disabled and the vision cache off.
"""

import argparse
import statistics
import subprocess
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from benchmarks.multimodal.benchmark_latency import stages
from benchmarks.multimodal.evaluate_prefill import TASKS, aggregate, long_workloads, timed
from benchmarks.multimodal.run_quantization import engine_options, request, rows, score
from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM
from myvllm.multimodal.inputs import processor_inputs
from myvllm.utils.experiment import ROOT, experiment_report, save_report, source_fingerprint


def hardware():
    return subprocess.run(
        ["nvidia-smi", "-q", "-d", "PERFORMANCE,TEMPERATURE,CLOCK,POWER"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def configure(engine, name, chunk=128, budget=512):
    settings = dict(
        vision_patch_backend="gemv" if name == "baseline" else "gemm",
        optimize_inputs=name == "all",
        max_prefill_chunk_tokens=chunk if name in ("schedule", "all") else 128,
        max_num_batched_tokens=budget if name in ("schedule", "all") else 512,
    )
    engine.settings = replace(engine.settings, **settings)
    engine.config.update(settings)
    engine.runner.config.update(settings)
    engine.runner.model.visual.patch_embed.backend = settings["vision_patch_backend"]
    engine.scheduler.max_prefill_chunk_tokens = settings["max_prefill_chunk_tokens"]
    engine.scheduler.max_num_batched_tokens = settings["max_num_batched_tokens"]
    return settings


def full_pass(engine, data, count=16):
    trials = []
    for task in TASKS:
        selected = [r for r in data if r["task"] == task]
        for offset in range(0, len(selected), 4):
            trials.append(timed(engine, selected[offset : offset + 4], count))
    return dict(summary=aggregate(trials), trials=trials)


def quality_pass(engine, data):
    records = []
    for task in TASKS:
        selected = [r for r in data if r["task"] == task]
        for offset in range(0, len(selected), 4):
            batch = selected[offset : offset + 4]
            results = engine.generate_batch(
                [request(r) for r in batch],
                SamplingParams(temperature=0, max_tokens=48 if task == "caption" else 16),
            )
            records.extend(
                dict(
                    id=r["id"],
                    task=task,
                    text=s["text"],
                    generation_tokens=s["token_ids"],
                    finish_reason=s["finish_reason"],
                    **score(r, s["text"]),
                )
                for r, s in zip(batch, results)
            )
    return records


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("patch", "sweep", "abba", "quality-batch", "profile"), required=True
    )
    parser.add_argument("--variant", choices=("float", "awq", "awq_kivi4"), default="awq")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument(
        "--setting", choices=("baseline", "patch", "schedule", "all"), default="all"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    fingerprint = source_fingerprint()
    data = rows()
    opts = engine_options(args.variant) | dict(
        max_model_length=2048,
        max_num_sequences=4,
        max_cached_blocks=256,
        max_num_batched_tokens=512,
        awq_prefill_optimized=False,
        vision_patch_backend="gemv",
        optimize_inputs=False,
    )
    result = dict(mode=args.mode, variant=args.variant, hardware_start=hardware())
    with MultimodalLLM(ROOT / "artifacts/models/Qwen3-VL-2B-Instruct", **opts) as e:
        workloads = long_workloads(e, data)
        if args.mode == "patch":
            patch = e.runner.model.visual.patch_embed
            records = []
            selected = [next(r for r in data if r["task"] == t) for t in ("caption", "vqa", "ocr")]
            for row in selected:
                pixels = processor_inputs(e.processor, request(row))["pixel_values"].cuda().half()
                expected = torch.nn.functional.linear(
                    pixels.float(), patch.proj.weight.flatten(1).float(), patch.proj.bias.float()
                ).half()
                record = dict(id=row["id"], patches=pixels.shape[0], channels=pixels.shape[1])
                for backend in ("gemv", "gemm"):
                    patch.backend = backend
                    output = patch(pixels)
                    error = float(
                        (output.float() - expected.float()).norm() / expected.float().norm()
                    )
                    assert error < 0.001, (backend, error)
                    for _ in range(3):
                        patch(pixels)
                    trials = []
                    for _ in range(5):
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        for _ in range(5):
                            patch(pixels)
                        torch.cuda.synchronize()
                        trials.append((time.perf_counter() - start) * 1000 / 5)
                    record[backend] = dict(
                        relative_l2_to_fp32=error,
                        median_ms=statistics.median(trials),
                        trials_ms=trials,
                    )
                records.append(record)
                print(record, flush=True)
            result["records"] = records
        elif args.mode == "sweep":
            records = []
            for chunk, budget in [
                (128, 512),
                (256, 512),
                (512, 512),
                (128, 1024),
                (256, 1024),
                (512, 1024),
            ]:
                config = configure(e, "schedule", chunk, budget)
                full_pass(e, data)
                record = dict(config=config, **full_pass(e, data), stress={})
                for w in workloads:
                    timed(e, w["rows"], 32)
                    trials = [timed(e, w["rows"], 32) for _ in range(3)]
                    record["stress"][w["name"]] = dict(
                        prompt_tokens=[r["stress_prompt_tokens"] for r in w["rows"]],
                        summary=aggregate(trials),
                        trials=trials,
                    )
                records.append(record)
                print("SWEEP", chunk, budget, record["summary"], flush=True)
            result["records"] = records
        elif args.mode == "abba":
            order = ["baseline", "patch", "schedule", "all"]
            records = []
            for index, name in enumerate(order + order + list(reversed(order))):
                config = configure(e, name, args.chunk, args.budget)
                record = dict(
                    index=index, setting=name, warmup=index < 4, config=config, **full_pass(e, data)
                )
                records.append(record)
                print("PASS", index, name, record["summary"], flush=True)
            result["records"] = records
            result["stress"] = {}
            for w in [workloads[4], workloads[5], workloads[7]]:
                trials = []
                for index, name in enumerate(order + order + list(reversed(order))):
                    configure(e, name, args.chunk, args.budget)
                    trial = timed(e, w["rows"], 32)
                    if index >= 4:
                        trials.append(dict(setting=name, trial=trial))
                result["stress"][w["name"]] = dict(
                    prompt_tokens=[r["stress_prompt_tokens"] for r in w["rows"]], trials=trials
                )
        elif args.mode == "quality-batch":
            result["results"] = {}
            for name in ("baseline", "patch", "schedule", "all"):
                configure(e, name, args.chunk, args.budget)
                result["results"][name] = quality_pass(e, data)
                print("QUALITY", name, len(result["results"][name]), flush=True)
        else:
            configure(e, args.setting, args.chunk, args.budget)
            reps = [next(r for r in data if r["task"] == t) for t in TASKS]
            for selected, count in [
                (reps, 16),
                (workloads[5]["rows"], 32),
                (workloads[7]["rows"], 32),
            ]:
                timed(e, selected, count)
            ledger = defaultdict(lambda: dict(exclusive_ms=0.0, inclusive_ms=0.0, calls=0))
            torch.cuda.cudart().cudaProfilerStart()
            with stages(e, ledger), torch.cuda.nvtx.range("vl/workload"):
                timed(e, reps, 16)
                timed(e, workloads[5]["rows"], 32)
                timed(e, workloads[7]["rows"], 32)
            torch.cuda.cudart().cudaProfilerStop()
            result["stages"] = dict(ledger)
        result["memory_profile"] = e.runner.memory_profile
        result["effective_final_config"] = dict(e.config)
        result["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    assert fingerprint == source_fingerprint(), "Sources changed during evaluation"
    result["hardware_end"] = hardware()
    save_report(
        args.output,
        experiment_report(
            result,
            model=ROOT / "artifacts/models/Qwen3-VL-2B-Instruct",
            engine_config=opts,
            workload=dict(
                cases=408,
                batch=4,
                chunk=args.chunk,
                budget=args.budget,
                setting=args.setting,
                evaluation_sha256=__import__("hashlib")
                .sha256((ROOT / "benchmarks/multimodal/data_real/evaluation.jsonl").read_bytes())
                .hexdigest(),
            ),
            measurement=dict(
                output_tokens=16,
                stress_output_tokens=32,
                cpu_threads=4,
                vision_cache=False,
                clocks_locked=False,
            ),
        ),
    )


if __name__ == "__main__":
    main()
