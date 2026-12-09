"""Fixed mixed-modality, mixed-length batch matrix for float/AWQ/KIVI4.

Padding is an engineering stress test, not additional independent benchmark data.
All variants use identical inputs, KV capacity, graph capacity and scheduling.
"""

import argparse
import hashlib
import json
import signal
import statistics
from collections import Counter
from pathlib import Path

import torch

from benchmarks.multimodal.benchmark_pipeline import hardware
from benchmarks.multimodal.evaluate_prefill import aggregate, timed
from benchmarks.multimodal.official_scoring import scorer_identity
from benchmarks.multimodal.run_quantization import engine_options, request, rows, score
from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM
from myvllm.multimodal.inputs import processor_inputs
from myvllm.utils.experiment import ROOT, experiment_report, save_report, source_fingerprint

TASKS = ("text", "vqa", "caption", "ocr")
PROFILES = ("native", "512", "1024", "1536", "heterogeneous")
BATCHES = (1, 2, 4, 8)
VARIANTS = ("float", "awq", "kivi4", "awq_kivi4")


def interleave(data):
    groups = {t: [r for r in data if r["task"] == t] for t in TASKS}
    return [
        groups[t][i]
        for i in range(max(map(len, groups.values())))
        for t in TASKS
        if i < len(groups[t])
    ]


def prepare(processor, data):
    selected = interleave(
        [r for t, n in zip(TASKS, (4, 8, 4, 8)) for r in [x for x in data if x["task"] == t][:n]]
    )
    filler = processor.tokenizer.encode(
        " Background information. The sky is blue. The road is long.", add_special_tokens=False
    )
    prepared = {}
    for i, row in enumerate(selected):
        native = processor_inputs(processor, request(row))["input_ids"].numel()
        for profile in PROFILES:
            target = (
                (None, 512, 1024, 1536)[(i // 4 + i % 4) % 4]
                if profile == "heterogeneous"
                else None
                if profile == "native"
                else int(profile)
            )
            candidate = dict(
                row,
                original_id=row["id"],
                id=f"{profile}/{row['id']}",
                profile=profile,
                native_tokens=native,
                target_tokens=target,
            )
            if target is not None:
                extra = max(0, target - native)
                candidate["text"] = (
                    "Unrelated background (ignore it): "
                    + processor.tokenizer.decode((filler * (extra // len(filler) + 1))[:extra])
                    + "\nQuestion: "
                    + row["text"]
                )
            actual = processor_inputs(processor, request(candidate))["input_ids"].numel()
            assert actual + 64 <= 2048
            if target is not None:
                assert target <= actual <= target + 32, (target, actual)
            candidate["prompt_tokens"] = actual
            prepared[(profile, row["id"])] = candidate
    quality = {p: [prepared[(p, r["id"])] for r in selected] for p in PROFILES}
    perf_ids = {r["id"] for t in TASKS for r in [x for x in selected if x["task"] == t][:2]}
    performance = {p: [r for r in quality[p] if r["original_id"] in perf_ids] for p in PROFILES}
    return quality, performance


def groups(records):
    result = {}
    for task in TASKS:
        subset = [r for r in records if r["task"] == task]
        result[task] = dict(
            cases=len(subset),
            scores={
                k: statistics.mean(r["scores"][k] for r in subset) for k in subset[0]["scores"]
            },
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.repeats < 2:
        p.error("At least two measured rounds are required")
    torch.set_num_threads(4)
    fingerprint = source_fingerprint()
    opts = engine_options(args.variant) | dict(
        max_model_length=2048,
        max_num_sequences=8,
        max_cached_blocks=448,
        gpu_memory_utilization=0.95,
        max_num_batched_tokens=512,
        max_prefill_chunk_tokens=128,
        awq_prefill_optimized=False,
        awq_prefill_kernel="legacy",
    )
    result = dict(
        complete=False, variant=args.variant, quality={}, performance={}, hardware_start=hardware()
    )
    identity = {}

    def save():
        save_report(
            args.output,
            experiment_report(
                result,
                model=ROOT / "artifacts/models/Qwen3-VL-2B-Instruct",
                engine_config=opts,
                workload=identity,
                measurement=dict(
                    output_tokens=[16, 64],
                    warmup_per_cell=1,
                    repeats=args.repeats,
                    timing="processor+copies+vision+prefill+decode+synchronized completion",
                    vision_cache=False,
                    clocks_locked=False,
                    cpu_threads=4,
                ),
            ),
        )

    def timeout(signum, frame):
        raise TimeoutError("A single batch exceeded 90 seconds; no latency result accepted")

    signal.signal(signal.SIGALRM, timeout)
    try:
        with MultimodalLLM(ROOT / "artifacts/models/Qwen3-VL-2B-Instruct", **opts) as engine:
            actual_blocks = engine.config["max_cached_blocks"]
            assert actual_blocks == opts["max_cached_blocks"] == 448, (
                "KV allocation was clamped; reject unequal-capacity measurement",
                actual_blocks,
            )
            assert len(engine.scheduler.block_manager.blocks) == actual_blocks
            result["actual_engine_config"] = dict(engine.config)
            result["kv_blocks"] = actual_blocks
            result["preemptions"] = 0
            original_preempt = engine.scheduler.preempt

            def count_preempt(sequence):
                result["preemptions"] += 1
                return original_preempt(sequence)

            engine.scheduler.preempt = count_preempt
            data = rows()
            quality, performance = prepare(engine.processor, data)
            serialized = json.dumps(quality, sort_keys=True, ensure_ascii=False)
            identity.update(
                protocol="mixed-quantization-v2-fixed-capacity",
                prepared_sha256=hashlib.sha256(serialized.encode()).hexdigest(),
                profiles=PROFILES,
                batches=BATCHES,
                stress_quality_unique_cases=24,
                full_native_quality_cases=408,
                padding="irrelevant text; original real image, question and references retained",
                official_scorers=scorer_identity(),
                quality_inputs=quality,
                performance_inputs=performance,
            )
            save()
            # Fixed-token timings precede quality; each cell has its own warmup.
            cells = [
                (profile, batch, count)
                for profile in PROFILES
                for batch in BATCHES
                for count in ([16, 64] if profile == "heterogeneous" else [16])
            ]
            for profile, batch, count in cells:
                selected = performance[profile]
                key = f"{profile}/b{batch}/out{count}"
                trials = []
                for repeat in range(args.repeats + 1):
                    batches = [selected[i : i + batch] for i in range(0, len(selected), batch)]
                    if repeat % 2:
                        batches = list(reversed(batches))
                    for chunk in batches:
                        signal.alarm(90)
                        trial = timed(engine, chunk, count)
                        signal.alarm(0)
                        assert result["preemptions"] == 0, "Cache-pressure timing rejected"
                        if repeat:
                            trials.append(dict(round=repeat, **trial))
                lengths = [r["prompt_tokens"] for r in selected]
                summaries = [
                    aggregate([t for t in trials if t["round"] == i])
                    for i in range(1, args.repeats + 1)
                ]
                result["performance"][key] = dict(
                    batch=batch,
                    output_tokens=count,
                    profile=profile,
                    prompt_tokens=lengths,
                    image_requests=sum(bool(r.get("image")) for r in selected),
                    task_counts=dict(Counter(r["task"] for r in selected)),
                    trials=trials,
                    summary=aggregate(trials),
                    rounds=summaries,
                )
                save()
                print("PERF", args.variant, key, result["performance"][key]["summary"], flush=True)
            # All 408 original cases, interleaved across tasks, in batches of 8.
            # Pure text has only four cases; most later batches contain images only.
            full = interleave(data)
            workloads = [("full_native/b8", full, 8)] + [
                (f"{profile}/b{batch}", quality[profile], batch)
                for profile in PROFILES
                for batch in BATCHES
            ]
            for key, selected, batch in workloads:
                records = []
                for i in range(0, len(selected), batch):
                    chunk = selected[i : i + batch]
                    signal.alarm(90)
                    generated = engine.generate_batch(
                        [request(r) for r in chunk], SamplingParams(temperature=0, max_tokens=48)
                    )
                    signal.alarm(0)
                    assert result["preemptions"] == 0, "Unexpected KV pressure during quality test"
                    for row, output in zip(chunk, generated):
                        records.append(
                            dict(
                                id=row["id"],
                                original_id=row.get("original_id", row["id"]),
                                task=row["task"],
                                image=bool(row.get("image")),
                                prompt_tokens=row.get("prompt_tokens"),
                                text=output["text"],
                                token_ids=output["token_ids"],
                                finish_reason=output["finish_reason"],
                                scores=score(row, output["text"]),
                            )
                        )
                result["quality"][key] = dict(records=records, groups=groups(records), batch=batch)
                save()
                print("QUALITY", args.variant, key, result["quality"][key]["groups"], flush=True)
            assert result["preemptions"] == 0, (
                "Reject cache-pressure timing as a quantization compute comparison"
            )
            assert all(b.ref_count == 0 for b in engine.scheduler.block_manager.blocks)
            result["memory_profile"] = engine.runner.memory_profile
            if engine.runner.kivi_cache:
                result["compressed_pages"] = engine.runner.kivi_cache.compressed_pages
                assert result["compressed_pages"] > 0
        assert fingerprint == source_fingerprint(), "Code changed during measurement"
        result.update(complete=True, hardware_end=hardware())
        save()
    except Exception as exc:
        signal.alarm(0)
        result["failure"] = dict(type=type(exc).__name__, message=str(exc))
        save()
        raise
    print("COMPLETE", args.variant, flush=True)


if __name__ == "__main__":
    main()
