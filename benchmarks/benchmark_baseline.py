"""Fixed current-engine latency/throughput/memory baseline, with raw warm trials.

No network transport; request construction/admission occurs before timing. Each
step is synchronized so token timestamps represent completed GPU work. Timing
includes scheduler, token selection and this instrumentation. Never compare these
numbers against a benchmark with a different timing boundary.
"""

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from myvllm import LLM, SamplingParams
from myvllm.utils.experiment import ROOT, experiment_report, save_report

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def telemetry():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def run_batch(engine, prompts, params):
    sequences = [engine._make_sequence(ids, params) for ids in prompts]
    for sequence in sequences:
        engine.scheduler.add_sequence(sequence)
    timestamps = {sequence.seq_id: [] for sequence in sequences}
    torch.cuda.synchronize()
    started = time.perf_counter()
    while not engine.scheduler.is_finished():
        engine.step()
        torch.cuda.synchronize()
        now = time.perf_counter()
        # step() returns only finished requests, so observe each live Sequence's
        # completion transition rather than treating its return as token events.
        for sequence in sequences:
            count = len(sequence.completion_token_ids)
            previous = len(timestamps[sequence.seq_id])
            if count > previous:
                if count != previous + 1:
                    raise RuntimeError("A step emitted an unexpected number of completion tokens")
                timestamps[sequence.seq_id].append(now)
    finished = time.perf_counter()
    counts = [len(sequence.completion_token_ids) for sequence in sequences]
    if counts != [params.max_tokens] * len(prompts) or any(
        len(timestamps[s.seq_id]) != n for s, n in zip(sequences, counts)
    ):
        raise RuntimeError("Completion tokens/timestamps do not match fixed workload")
    if any(block.ref_count for block in engine.scheduler.block_manager.blocks):
        raise RuntimeError("KV references not released after performance trial")
    requests = []
    for sequence in sequences:
        times = timestamps[sequence.seq_id]
        requests.append(
            {
                "ttft_ms": (times[0] - started) * 1000,
                "tpot_ms": (times[-1] - times[0]) * 1000 / (len(times) - 1),
                "itl_ms": [(b - a) * 1000 for a, b in zip(times, times[1:])],
                "e2e_ms": (times[-1] - started) * 1000,
                "completion_tokens": len(times),
            }
        )
    return {
        "seconds": finished - started,
        "completion_tokens": sum(counts),
        "tokens_per_second": sum(counts) / (finished - started),
        "requests": requests,
    }


def benchmark(model, dtype, policy, case):
    from scripts.prepare_eval_data import verify

    verify(ROOT / "benchmarks/data")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    data = ROOT / "benchmarks/data/evaluation.jsonl"
    rows = sorted(
        [
            json.loads(line)
            for line in data.read_text().splitlines()
            if json.loads(line)["dataset"] == "wikitext2"
        ],
        key=lambda row: row["id"],
    )
    eligible = [
        (row["id"], tokenizer.encode(row["text"], add_special_tokens=False)) for row in rows
    ]
    selected = [
        (name, ids[: case["prompt_tokens"]])
        for name, ids in eligible
        if len(ids) >= case["prompt_tokens"]
    ][: case["batch"]]
    if len(selected) != case["batch"]:
        raise RuntimeError("Not enough natural-text samples for fixed performance case")
    config = policy["engine_config"] | {"model_name_or_path": model, "dtype": dtype}
    params = SamplingParams(
        temperature=policy["temperature"],
        max_tokens=policy["generation_tokens"],
        ignore_eos=policy["ignore_eos"],
    )
    before = telemetry()
    trials = []
    with LLM(config) as engine:
        prompts = [ids for _, ids in selected]
        for _ in range(policy["warmup_runs"]):
            run_batch(engine, prompts, params)
        model_bytes = sum(
            p.numel() * p.element_size() for p in engine.model_runner.model.parameters()
        )
        weight_bytes = engine.model_runner.memory_profile["model_weight_bytes"]
        kv_bytes = engine.model_runner.memory_profile["kv_bytes"]
        for trial in range(policy["repeats"]):
            torch.cuda.reset_peak_memory_stats()
            row = run_batch(engine, prompts, params)
            row.update(
                trial=trial,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
            trials.append(row)
            print(
                f"performance {Path(model).name}/{dtype}/{case['name']} trial={trial}: {row['tokens_per_second']:.2f} tok/s",
                flush=True,
            )
        if engine.model_runner.kivi_cache is not None:
            engine.model_runner.memory_profile["kv_compressed_page_transitions"] = (
                engine.model_runner.kivi_cache.compressed_pages
            )
        memory_profile = engine.model_runner.memory_profile
        runtime_config = dict(engine.config)
        graph_batches = list(engine.model_runner.graphs)
        short_graph_batches = list(engine.model_runner.short_graphs)
    after = telemetry()

    def summary_values(values):
        return {"median": statistics.median(values), "min": min(values), "max": max(values)}

    summary = {
        "tokens_per_second": summary_values([t["tokens_per_second"] for t in trials]),
        "seconds": summary_values([t["seconds"] for t in trials]),
        "ttft_ms": summary_values(
            [statistics.median(r["ttft_ms"] for r in t["requests"]) for t in trials]
        ),
        "tpot_ms": summary_values(
            [statistics.median(r["tpot_ms"] for r in t["requests"]) for t in trials]
        ),
        "peak_allocated_bytes": max(t["peak_allocated_bytes"] for t in trials),
        "peak_reserved_bytes": max(t["peak_reserved_bytes"] for t in trials),
        "model_parameter_bytes": model_bytes,
        "model_weight_bytes": weight_bytes,
        "kv_capacity_bytes": kv_bytes,
    }
    return experiment_report(
        {
            "dtype": dtype,
            "case": case,
            "trials": trials,
            "summary": summary,
            "memory_profile": memory_profile,
            "cuda_graph_batches": graph_batches,
            "cuda_graph_short_batches": short_graph_batches,
            "telemetry_before": before,
            "telemetry_after": after,
        },
        model=model,
        engine_config=runtime_config,
        workload={
            "collection": "minivllm-small-v1",
            "evaluation_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
            "source_ids": [name for name, _ in selected],
            "prompt_token_sha256": [
                hashlib.sha256(json.dumps(ids).encode()).hexdigest() for _, ids in selected
            ],
            "prompt_tokens": case["prompt_tokens"],
            "batch": case["batch"],
            "generation_tokens": params.max_tokens,
            "sampling": {"temperature": 0, "ignore_eos": True},
            "prefix_caching": False,
        },
        measurement={
            "warmup_runs": policy["warmup_runs"],
            "repeats": policy["repeats"],
            "includes_initialization": False,
            "includes_prefill": True,
            "includes_request_creation_admission": False,
            "cuda_synchronize_each_step": True,
            "process_isolation": "model/dtype/case",
            "gpu_clocks_locked": False,
            "memory_kind": "PyTorch allocated/reserved; not total driver/process VRAM",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks/baseline_config.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Performance baseline requires CUDA")
    policy = json.loads(args.config.read_text())["performance"]
    case = next(c for c in policy["cases"] if c["name"] == args.case)
    save_report(args.output, benchmark(args.model, args.dtype, policy, case))


if __name__ == "__main__":
    main()
