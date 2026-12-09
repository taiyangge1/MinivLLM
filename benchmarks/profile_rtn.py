"""Nsight CUDA/NVTX capture and verified SQLite accounting for RTN linears.

Run recording under nsys with node-level graph tracing, export SQLite, then
use --analyze. Raw artifacts stay in /tmp; publish only consolidated evidence.
"""

import argparse
import bisect
import hashlib
import json
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

from myvllm.utils.experiment import ROOT

sys.path.insert(0, str(ROOT))
import torch
from transformers import AutoTokenizer

from benchmarks.benchmark_baseline import run_batch, telemetry
from benchmarks.profile_kivi import analyze, implementation_sha256, kernel_resources
from myvllm import LLM, SamplingParams
from myvllm.utils.experiment import experiment_report, save_report, source_fingerprint
from scripts.prepare_eval_data import verify


@contextmanager
def ranges():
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
            fn = getattr(owner, method)

            def wrap(fn, label):
                @wraps(fn)
                def call(*a, **kw):
                    with torch.cuda.nvtx.range("stage/" + label):
                        return fn(*a, **kw)

                return call

            originals.append((owner, method, fn))
            setattr(owner, method, wrap(fn, label))
        yield
    finally:
        for owner, method, fn in reversed(originals):
            setattr(owner, method, fn)


def record(a):
    assert a.repeats > 0 and a.controls > 0
    policy = json.loads((ROOT / "benchmarks/rtn_config.json").read_text())["performance"]
    case = next(c for c in policy["cases"] if c["name"] == a.case)
    verify(ROOT / "benchmarks/data")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    data = ROOT / "benchmarks/data/evaluation.jsonl"
    rows = sorted(
        [
            json.loads(line)
            for line in data.read_text().splitlines()
            if json.loads(line)["dataset"] == "wikitext2"
        ],
        key=lambda r: r["id"],
    )
    selected = []
    for r in rows:
        ids = tok.encode(r["text"], add_special_tokens=False, verbose=False)
        if len(ids) >= case["prompt_tokens"]:
            selected.append((r["id"], ids[: case["prompt_tokens"]]))
        if len(selected) == case["batch"]:
            break
    assert len(selected) == case["batch"]
    config = policy["engine_config"] | {"model_name_or_path": a.model, "dtype": "float16"}
    config["weight_quantization"] = {"float": None, "rtn4": "rtn", "awq4": "awq"}[a.variant]
    config["awq_checkpoint"] = a.awq_checkpoint if a.variant == "awq4" else None
    params = SamplingParams(temperature=0, max_tokens=policy["generation_tokens"], ignore_eos=True)
    before = telemetry()
    fingerprint = source_fingerprint()
    implementation = implementation_sha256()
    steps = []
    with LLM(config) as engine:
        prompts = [ids for _, ids in selected]
        for _ in range(policy["warmup_runs"]):
            run_batch(engine, prompts, params)
        controls = [run_batch(engine, prompts, params) for _ in range(a.controls)]
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            with ranges():
                for trial in range(a.repeats):
                    seqs = [engine._make_sequence(ids, params) for ids in prompts]
                    for seq in seqs:
                        engine.scheduler.add_sequence(seq)
                    torch.cuda.synchronize()
                    index = 0
                    while not engine.scheduler.is_finished():
                        label = f"step/{trial}/{index}"
                        with torch.cuda.nvtx.range(label):
                            started = time.perf_counter()
                            _, _, prefill = engine.step()
                            torch.cuda.synchronize()
                            elapsed = (time.perf_counter() - started) * 1000
                        cache = engine.model_runner.kivi_cache
                        compression = cache.compression_count if cache else 0
                        phase = (
                            "prefill"
                            if prefill
                            else ("decode_flush" if compression else "decode_ordinary")
                        )
                        steps.append(
                            dict(
                                label=label,
                                phase=phase,
                                wall_ms=elapsed,
                                compression_count=compression,
                            )
                        )
                        index += 1
                    assert all(len(s.completion_token_ids) == params.max_tokens for s in seqs)
                    assert not any(b.ref_count for b in engine.scheduler.block_manager.blocks)
        finally:
            torch.cuda.profiler.stop()
        config = dict(engine.config)
        resources = kernel_resources()
        from myvllm.layers import rtn

        for fn in vars(rtn).values():
            if not hasattr(fn, "device_caches"):
                continue
            for cache in fn.device_caches.values():
                for kernel in cache[0].values():
                    if kernel.module is None:
                        continue
                    resources.append(
                        dict(
                            name=kernel.name,
                            constants={str(k): v for k, v in kernel.src.constants.items()},
                            registers_per_thread=kernel.n_regs,
                            local_bytes_per_thread=kernel.n_spills * 4,
                            shared_bytes=kernel.metadata.shared,
                            num_warps=kernel.metadata.num_warps,
                        )
                    )
    assert fingerprint == source_fingerprint()
    report = experiment_report(
        dict(
            variant=a.variant,
            case=case,
            steps=steps,
            controls=controls,
            control_e2e_median_ms=1000 * statistics.median(c["seconds"] for c in controls),
            profiled_e2e_mean_ms=sum(s["wall_ms"] for s in steps) / a.repeats,
            implementation_sha256=implementation,
            kernel_resources=resources,
            telemetry_before=before,
            telemetry_after=telemetry(),
        ),
        model=a.model,
        engine_config=config,
        workload=dict(
            case=case,
            generation_tokens=params.max_tokens,
            source_ids=[n for n, _ in selected],
            evaluation_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
            prompt_token_sha256=[
                hashlib.sha256(json.dumps(ids).encode()).hexdigest() for _, ids in selected
            ],
        ),
        measurement=dict(
            profiler="Nsight Systems CUDA/NVTX",
            repeats=a.repeats,
            controls=a.controls,
            warmup_runs=policy["warmup_runs"],
            cuda_graph_nodes=True,
            cuda_synchronize_each_step=True,
            includes_initialization=False,
            clocks_locked=False,
        ),
    )
    save_report(a.output, report)
    print(
        json.dumps(
            dict(variant=a.variant, steps=len(steps), control_ms=report["control_e2e_median_ms"])
        ),
        flush=True,
    )


def analyze_sqlite(stem, output):
    for suffix in (".sqlite", ".json", ".nsys-rep"):
        if not Path(str(stem) + suffix).is_file():
            raise ValueError(f"Missing Nsight artifact: {stem}{suffix}")
    c = sqlite3.connect(str(stem) + ".sqlite")
    c.row_factory = sqlite3.Row
    strings = dict(c.execute("select id,value from StringIds"))
    tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    report = json.loads(Path(str(stem) + ".json").read_text())
    events = []
    for r in c.execute("select * from NVTX_EVENTS where end is not null"):
        name = r["text"] or strings.get(r["textId"], "")
        events.append(
            dict(
                cat="user_annotation",
                name=name,
                ts=r["start"] / 1000,
                dur=(r["end"] - r["start"]) / 1000,
                tid=r["globalTid"],
            )
        )
    for table, cat in [
        ("CUPTI_ACTIVITY_KIND_RUNTIME", "cuda_runtime"),
        ("CUPTI_ACTIVITY_KIND_DRIVER", "cuda_driver"),
    ]:
        if table not in tables:
            continue
        for r in c.execute("select * from " + table):
            events.append(
                dict(
                    cat=cat,
                    name=strings[r["nameId"]],
                    ts=r["start"] / 1000,
                    dur=(r["end"] - r["start"]) / 1000,
                    args={"correlation": r["correlationId"]},
                )
            )
    graph_kernels = 0
    for table, cat in [
        ("CUPTI_ACTIVITY_KIND_KERNEL", "kernel"),
        ("CUPTI_ACTIVITY_KIND_MEMCPY", "gpu_memcpy"),
        ("CUPTI_ACTIVITY_KIND_MEMSET", "gpu_memset"),
    ]:
        if table not in tables:
            continue
        for r in c.execute("select * from " + table):
            args = {"correlation": r["correlationId"]}
            if cat == "kernel":
                name = strings[r["demangledName"]]
                for key in (
                    "graphNodeId",
                    "graphId",
                    "registersPerThread",
                    "localMemoryPerThread",
                    "dynamicSharedMemory",
                    "gridX",
                    "gridY",
                    "gridZ",
                    "blockX",
                ):
                    args[key] = r[key]
                graph_kernels += bool(r["graphNodeId"])
            else:
                name = cat
            events.append(
                dict(
                    cat=cat,
                    name=name,
                    ts=r["start"] / 1000,
                    dur=(r["end"] - r["start"]) / 1000,
                    args=args,
                )
            )
    c.close()
    trace = Path(str(stem) + "-converted.json")
    trace.write_text(json.dumps({"traceEvents": events}))
    summary = analyze(trace, report["steps"])
    assert not summary["gpu_events_outside_steps"], summary["gpu_events_outside_steps"]
    for s in report["steps"]:
        # Also count every quantized projection inside replayed graphs.
        begin = next(e for e in events if e["cat"] == "user_annotation" and e["name"] == s["label"])
        kernels = [
            e
            for e in events
            if e["cat"] == "kernel" and begin["ts"] <= e["ts"] <= begin["ts"] + begin["dur"]
        ]
        quantized = [
            e
            for e in kernels
            if e["name"].startswith(("_gemv", "_gemm", "_dequantize_weight"))
            and not e["name"].startswith("_gemm_reduce")
        ]
        s["rtn_projection_kernels"] = len(quantized)
        if report["variant"] in {"rtn4", "awq4"}:
            assert len(quantized) == 4 * report["engine_config"]["num_layers"], s

        assert s["attention_compute_kernels"] == report["engine_config"]["num_layers"], s
        expected = 0
        assert s["attention_reduce_kernels"] == expected, s
    # Per-step API and graph-launch evidence, all durations are inclusive GPU-independent CPU API time.
    spans = sorted(
        [e for e in events if e["cat"] == "user_annotation" and e["name"].startswith("step/")],
        key=lambda e: e["ts"],
    )
    starts = [e["ts"] for e in spans]
    by_label = {s["label"]: s for s in report["steps"]}
    api = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    launches = defaultdict(int)
    for e in events:
        if e["cat"] not in {"cuda_runtime", "cuda_driver"}:
            continue
        i = bisect.bisect_right(starts, e["ts"]) - 1
        if i < 0 or e["ts"] > spans[i]["ts"] + spans[i]["dur"]:
            continue
        phase = by_label[spans[i]["name"]]["phase"]
        api[phase][e["name"]][0] += 1
        api[phase][e["name"]][1] += e["dur"] / 1000
        if "GraphLaunch" in e["name"]:
            launches[phase] += 1
    for phase, groups in api.items():
        count = summary["phases"][phase]["steps"]
        summary["phases"][phase]["cuda_apis"] = [
            dict(name=n, calls_per_step=v[0] / count, ms_per_step=v[1] / count)
            for n, v in sorted(groups.items(), key=lambda kv: -kv[1][1])
        ]
        summary["phases"][phase]["graph_launches_per_step"] = launches[phase] / count
    report.update(summary)
    report["nsight_validation"] = dict(
        total_kernels=sum(e["cat"] == "kernel" for e in events),
        graph_node_kernels=graph_kernels,
        steps=len(report["steps"]),
        all_layer_counts_passed=True,
        all_reduce_counts_passed=True,
        all_rtn_projection_counts_passed=True,
        analysis_source_sha256=source_fingerprint(),
        source_sqlite=str(stem) + ".sqlite",
        source_report=str(stem) + ".nsys-rep",
        report_sha256=hashlib.sha256(Path(str(stem) + ".nsys-rep").read_bytes()).hexdigest(),
        sqlite_sha256=hashlib.sha256(Path(str(stem) + ".sqlite").read_bytes()).hexdigest(),
    )
    save_report(output, report)
    print(stem.name, report["nsight_validation"])
    for name, p in summary["phases"].items():
        print(
            name,
            {k: round(v, 4) for k, v in p.items() if isinstance(v, (int, float))},
            "attention",
            p["categories"]["attention_including_dequantization"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--awq-checkpoint")
    parser.add_argument("--variant", choices=["float", "rtn4", "awq4"])
    parser.add_argument("--case", default="long_b4")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--controls", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--analyze", type=Path, help="Nsight artifact stem: expects .json and .sqlite"
    )
    args = parser.parse_args()
    if args.analyze:
        analyze_sqlite(args.analyze, args.output)
    else:
        if args.variant == "awq4" and not args.awq_checkpoint:
            parser.error("AWQ capture requires --awq-checkpoint")
        if not args.model or not args.variant or min(args.repeats, args.controls) < 1:
            parser.error("Recording requires model, variant and positive repeat counts")
        record(args)


if __name__ == "__main__":
    main()
