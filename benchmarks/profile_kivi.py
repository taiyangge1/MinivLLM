"""Profile the pinned KIVI workload, including individual CUDA Graph nodes.

Raw Chrome traces stay outside version control. Percentages use SUM(kernel time),
not inclusive PyTorch operator times (which double-count nested operations).
"""

import argparse
import bisect
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import torch
from transformers import AutoTokenizer

from myvllm import LLM, SamplingParams
from myvllm.utils.experiment import ROOT, experiment_report, save_report

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_baseline import run_batch, telemetry


def implementation_sha256():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*.py")):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def kernel_resources():
    """Read loaded binaries, not occupancy estimates from Kineto's exporter.

    Triton 3.5 calls LOCAL_SIZE_BYTES / 4 `n_spills`. Local allocation is evidence
    of local storage, but is not a measured spill-load/store count.
    """
    from myvllm.layers import attention, kivi, kivi_attention

    result = []
    for fn in (
        attention.paged_attention_decode_kernel,
        attention.paged_attention_prefill_kernel,
        kivi_attention._decode,
        kivi_attention._decode_reduce,
        kivi_attention._prefill,
        kivi._compress,
    ):
        for cache in fn.device_caches.values():
            for kernel in cache[0].values():
                if kernel.module is None:
                    continue
                result.append(
                    dict(
                        name=kernel.name,
                        hash=kernel.hash,
                        constants={str(key): value for key, value in kernel.src.constants.items()},
                        registers_per_thread=kernel.n_regs,
                        local_bytes_per_thread=kernel.n_spills * 4,
                        shared_bytes=kernel.metadata.shared,
                        num_warps=kernel.metadata.num_warps,
                    )
                )
    return result


def category(name):
    if name.startswith("_dequantize_weight"):
        return "weight_dequantization"
    if name.startswith("_awq_scale_rows"):
        return "awq_input_scaling"
    if name.startswith(("_prefill", "_decode", "paged_attention_", "flash_attention_")):
        return "attention_including_dequantization"
    if name.startswith("_compress"):
        return "kv_compression"
    if name.startswith(("_store", "store_kvcache")):
        return "kv_store"
    if name.startswith("_mark_rows"):
        return "kv_row_mapping"
    if any(part in name.lower() for part in ("gemm", "gemv", "cutlass", "xmma")):
        return "model_linear"
    if "rsqrt" in name:
        return "model_rmsnorm"
    if "silu" in name:
        return "model_silu"
    if "cat" in name and "triton" in name:
        return "model_rope"
    if "argmax" in name:
        return "sampling"
    if any(part in name.lower() for part in ("copy", "fill", "elementwise", "index")):
        return "tensor_maintenance_and_elementwise"
    return "other"


def union_us(intervals):
    total = 0.0
    end = float("-inf")
    for left, right in sorted(intervals):
        total += max(0.0, right - max(end, left))
        end = max(end, right)
    return total


@contextmanager
def stage_ranges():
    """Temporary wrappers, installed AFTER warmup/graph capture; always restored."""
    import myvllm.engine.kivi_pages as pages
    from myvllm.engine.model_runner import ModelRunner
    from myvllm.engine.scheduler import Scheduler
    from myvllm.layers.kivi import KiviCache

    originals = []
    specs = [
        (Scheduler, "schedule", "scheduler"),
        (Scheduler, "postprocess", "postprocess"),
        (ModelRunner, "prepare_prefill", "input_prepare"),
        (ModelRunner, "prepare_decode", "input_prepare"),
        (ModelRunner, "run_model", "forward_submit"),
        (pages, "step_plan", "kv_step_plan"),
        (pages.DirectKiviPagePlanner, "plan", "kv_page_plan"),
        (KiviCache, "prepare", "kv_prepare"),
        (KiviCache, "_upload_map", "kv_map_upload"),
        (KiviCache, "finish", "kv_finish"),
    ]
    try:
        for owner, method, label in specs:
            original = getattr(owner, method)

            def make_wrapper(fn, stage):
                @wraps(fn)
                def wrapper(*args, **kwargs):
                    with torch.profiler.record_function("stage/" + stage):
                        return fn(*args, **kwargs)

                return wrapper

            originals.append((owner, method, original))
            setattr(owner, method, make_wrapper(original, label))
        yield
    finally:
        for owner, method, original in reversed(originals):
            setattr(owner, method, original)


def collect(engine, prompts, params, repeats, trace):
    steps = []
    with (
        stage_ranges(),
        torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        ) as profiler,
    ):
        for trial in range(repeats):
            sequences = [engine._make_sequence(ids, params) for ids in prompts]
            for sequence in sequences:
                engine.scheduler.add_sequence(sequence)
            torch.cuda.synchronize()
            index = 0
            while not engine.scheduler.is_finished():
                label = f"step/{trial}/{index}"
                with torch.profiler.record_function(label):
                    started = time.perf_counter()
                    _, _, prefill = engine.step()
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - started) * 1000
                cache = engine.model_runner.kivi_cache
                compression_count = cache.compression_count if cache else 0
                phase = (
                    "prefill"
                    if prefill
                    else ("decode_flush" if compression_count else "decode_ordinary")
                )
                steps.append(
                    dict(
                        label=label,
                        trial=trial,
                        index=index,
                        phase=phase,
                        compressed_pages=compression_count,
                        wall_ms=elapsed,
                    )
                )
                index += 1
            if any(len(s.completion_token_ids) != params.max_tokens for s in sequences):
                raise RuntimeError("Profiler workload did not emit the fixed number of tokens")
            if any(b.ref_count for b in engine.scheduler.block_manager.blocks):
                raise RuntimeError("KV references were not released")
    profiler.export_chrome_trace(str(trace))
    return steps


def analyze(trace, steps):
    events = json.loads(trace.read_text())["traceEvents"]
    spans = {
        e["name"]: e
        for e in events
        if e.get("cat") == "user_annotation" and e["name"].startswith("step/") and "dur" in e
    }
    ordered = sorted(steps, key=lambda s: spans[s["label"]]["ts"])
    starts = [spans[s["label"]]["ts"] for s in ordered]
    # CPU/GPU clocks can disagree by a few microseconds even across synchronize.
    # CUPTI launch correlation identifies ownership without clipping kernel time.
    api_steps = {}
    for event in events:
        if event.get("cat") not in {"cuda_runtime", "cuda_driver"}:
            continue
        index = bisect.bisect_right(starts, event["ts"]) - 1
        if index >= 0:
            span = spans[ordered[index]["label"]]
            if event["ts"] <= span["ts"] + span["dur"]:
                api_steps[event.get("args", {}).get("correlation")] = index
    buckets = defaultdict(lambda: dict(steps=[], kernels=[], activity=[], transfers=[], stages=[]))
    for step in ordered:
        step["attention_compute_kernels"] = 0
        step["attention_reduce_kernels"] = 0
        buckets[step["phase"]]["steps"].append(step)
    assigned = 0
    outside = 0
    excursions = []
    for event in events:
        if "dur" not in event:
            continue
        kind = event.get("cat", "")
        gpu = kind in {"kernel", "gpu_memcpy", "gpu_memset"}
        stage = kind == "user_annotation" and event["name"].startswith("stage/")
        if not gpu and not stage:
            continue
        index = bisect.bisect_right(starts, event["ts"]) - 1
        if gpu:
            index = api_steps.get(event.get("args", {}).get("correlation"), index)
        if index < 0:
            outside += int(gpu)
            continue
        span = spans[ordered[index]["label"]]
        excursion = max(
            span["ts"] - event["ts"], event["ts"] + event["dur"] - span["ts"] - span["dur"], 0
        )
        if excursion > (50 if gpu else 1):
            outside += int(gpu)
            continue
        if gpu and excursion > 1:
            excursions.append(
                dict(name=event["name"], step=ordered[index]["label"], outside_us=excursion)
            )
        bucket = buckets[ordered[index]["phase"]]
        if gpu:
            bucket["activity"].append((event["ts"], event["ts"] + event["dur"]))
            assigned += 1
            if kind == "kernel":
                bucket["kernels"].append(event)
                if event["name"].startswith("_decode_reduce"):
                    ordered[index]["attention_reduce_kernels"] += 1
                elif category(event["name"]) == "attention_including_dequantization":
                    ordered[index]["attention_compute_kernels"] += 1
            else:
                bucket["transfers"].append(event)
        else:
            bucket["stages"].append(event)
    result = {}
    for phase, bucket in buckets.items():
        count = len(bucket["steps"])
        total_us = sum(e["dur"] for e in bucket["kernels"])
        if not total_us:
            raise RuntimeError(f"No GPU kernels collected in {phase}; cannot report proportions")
        groups = defaultdict(lambda: [0.0, 0])
        names = defaultdict(list)
        for event in bucket["kernels"]:
            groups[category(event["name"])][0] += event["dur"]
            groups[category(event["name"])][1] += 1
            names[event["name"]].append(event)
        wall_ms = sum(s["wall_ms"] for s in bucket["steps"])
        busy_ms = union_us(bucket["activity"]) / 1000
        stages = defaultdict(list)
        for event in bucket["stages"]:
            # Exclusive among our coarse ranges; retain all PyTorch API time.
            children = [
                (e["ts"], e["ts"] + e["dur"])
                for e in bucket["stages"]
                if e is not event
                and e.get("tid") == event.get("tid")
                and event["ts"] <= e["ts"]
                and e["ts"] + e["dur"] <= event["ts"] + event["dur"]
            ]
            stages[event["name"]].append(event["dur"] - union_us(children))
        result[phase] = dict(
            steps=count,
            wall_ms_per_step=wall_ms / count,
            gpu_busy_ms_per_step=busy_ms / count,
            gpu_inactive_percent=100 * (1 - busy_ms / wall_ms),
            kernel_ms_per_step=total_us / count / 1000,
            transfer_ms_per_step=sum(e["dur"] for e in bucket["transfers"]) / count / 1000,
            categories={
                name: dict(
                    ms_per_step=us / count / 1000,
                    percent_kernel_time=100 * us / total_us,
                    calls_per_step=n / count,
                )
                for name, (us, n) in sorted(groups.items(), key=lambda kv: -kv[1][0])
            },
            cpu_stage_exclusive_ms_per_step={
                name: sum(values) / count / 1000 for name, values in stages.items()
            },
            kernels=[
                dict(
                    name=name,
                    calls=len(es),
                    ms_per_step=sum(e["dur"] for e in es) / count / 1000,
                    percent_kernel_time=100 * sum(e["dur"] for e in es) / total_us,
                    launch_metadata=es[0].get("args", {}),
                )
                for name, es in sorted(names.items(), key=lambda kv: -sum(e["dur"] for e in kv[1]))
            ],
        )
    return dict(
        phases=result,
        gpu_events_assigned=assigned,
        gpu_events_outside_steps=outside,
        clock_boundary_excursions=excursions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", choices=["float", "kivi4", "kivi2"], required=True)
    parser.add_argument("--case", default="long_b4")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    policy = json.loads((ROOT / "benchmarks/kivi_config.json").read_text())["performance"]
    case = next(c for c in policy["cases"] if c["name"] == args.case)
    from scripts.prepare_eval_data import verify

    verify(ROOT / "benchmarks/data")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    data = ROOT / "benchmarks/data/evaluation.jsonl"
    rows = sorted(
        [
            json.loads(line)
            for line in data.read_text().splitlines()
            if json.loads(line)["dataset"] == "wikitext2"
        ],
        key=lambda row: row["id"],
    )
    selected = [
        (r["id"], tokenizer.encode(r["text"], add_special_tokens=False, verbose=False))
        for r in rows
    ]
    selected = [
        (name, ids[: case["prompt_tokens"]])
        for name, ids in selected
        if len(ids) >= case["prompt_tokens"]
    ][: case["batch"]]
    if len(selected) != case["batch"]:
        raise RuntimeError("Insufficient fixed natural-text prompts")
    config = policy["engine_config"] | {"model_name_or_path": args.model, "dtype": "float16"}
    if args.variant == "float":
        config["kv_cache_quantization"] = None
    else:
        config["kv_cache_bits"] = int(args.variant[-1])
    params = SamplingParams(temperature=0, max_tokens=policy["generation_tokens"], ignore_eos=True)
    before = telemetry()
    implementation = implementation_sha256()
    with LLM(config) as engine:
        prompts = [ids for _, ids in selected]
        for _ in range(policy["warmup_runs"]):
            run_batch(engine, prompts, params)
        controls = [run_batch(engine, prompts, params) for _ in range(args.repeats)]
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        steps = collect(engine, prompts, params, args.repeats, args.trace)
        runtime_config = dict(engine.config)
        graph_batches = list(engine.model_runner.graphs)
        short_graph_batches = list(engine.model_runner.short_graphs)
        resources = kernel_resources()
    if implementation_sha256() != implementation:
        raise RuntimeError("Implementation changed during profiling")
    summary = analyze(args.trace, steps)
    if summary["gpu_events_outside_steps"]:
        raise RuntimeError("GPU events escaped synchronized step ranges")
    for step in steps:
        if step["attention_compute_kernels"] != runtime_config["num_layers"]:
            raise RuntimeError("Missing attention kernels, possibly incomplete CUDA Graph tracing")
        if step["attention_reduce_kernels"] not in (0, runtime_config["num_layers"]):
            raise RuntimeError("Incomplete split-KV reduction kernels")
    summary.update(
        variant=args.variant,
        case=case,
        implementation_sha256=implementation,
        raw_trace=str(args.trace.resolve()),
        raw_trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        controls=controls,
        steps=steps,
        cuda_graph_batches=graph_batches,
        cuda_graph_short_batches=short_graph_batches,
        kernel_resources=resources,
        telemetry_before=before,
        telemetry_after=telemetry(),
        control_e2e_median_ms=1000 * statistics.median(c["seconds"] for c in controls),
        profiled_e2e_mean_ms=sum(s["wall_ms"] for s in steps) / args.repeats,
    )
    report = experiment_report(
        summary,
        model=args.model,
        engine_config=runtime_config,
        workload=dict(
            case=case,
            generation_tokens=params.max_tokens,
            source_ids=[name for name, _ in selected],
            evaluation_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
            prompt_token_sha256=[
                hashlib.sha256(json.dumps(ids).encode()).hexdigest() for _, ids in selected
            ],
        ),
        measurement=dict(
            profiler="torch.profiler/CUPTI",
            repeats=args.repeats,
            warmup_runs=policy["warmup_runs"],
            cuda_graph_nodes=True,
            includes_initialization=False,
            cuda_synchronize_each_step=True,
            gpu_percent_denominator="sum of CUDA kernel durations",
            cpu_stages="exclusive among named stages; overlaps GPU execution",
            inactive="wall minus GPU activity union; NOT pure CPU time",
            clocks_locked=False,
        ),
    )
    save_report(args.output, report)
    print(
        json.dumps(
            {
                k: {f: v for f, v in p.items() if f != "kernels"}
                for k, p in summary["phases"].items()
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
