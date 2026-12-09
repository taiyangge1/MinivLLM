"""Same total VRAM budget, long-form outputs and real capacity pressure.

Reports fixed concurrency and a memory-aware admission baseline separately.
Timeouts are censored outcomes, never interpreted as physical CUDA OOM.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from benchmarks.multimodal.benchmark_pipeline import hardware
from benchmarks.multimodal.evaluate_prefill import aggregate
from benchmarks.multimodal.run_quantization import engine_options, request
from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT, experiment_report, save_report, source_fingerprint

DATA = Path(__file__).parent / "data_capacity/manifest.json"
VARIANTS = ("float", "awq", "kivi4", "awq_kivi4")


def frozen_data():
    data = json.loads(DATA.read_text())
    for name, digest in data["source_files"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    for row in data["image_sources"]:
        assert hashlib.sha256((ROOT / row["image"]).read_bytes()).hexdigest() == row["image_sha256"]
    assert (
        hashlib.sha256(
            json.dumps(data["profiles"], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        == data["prepared_sha256"]
    )
    return data


class WorkCounters:
    """CPU integers only, without trace snapshots or extra GPU synchronization."""

    def __init__(self, scheduler):
        self.values = dict(
            preemptions=0,
            discarded_tokens=0,
            recomputed_tokens=0,
            scheduled_tokens=0,
            prefill_tokens=0,
            decode_tokens=0,
            steps=0,
        )
        self.high_water = {}
        self.peak_live_blocks = 0
        preempt, post = scheduler.preempt, scheduler.postprocess

        def counted_preempt(seq):
            self.values["preemptions"] += 1
            self.values["discarded_tokens"] += seq.num_cached_tokens
            return preempt(seq)

        def counted_post(seqs, tokens):
            self.values["steps"] += 1
            self.peak_live_blocks = max(
                self.peak_live_blocks, len(scheduler.block_manager.used_block_ids)
            )
            for seq in seqs:
                start = seq.num_cached_tokens
                end = start + seq.num_scheduled_tokens
                high = self.high_water.get(seq.seq_id, 0)
                self.values["recomputed_tokens"] += max(0, min(end, high) - start)
                self.high_water[seq.seq_id] = max(high, end)
                self.values["scheduled_tokens"] += end - start
                self.values["prefill_tokens" if seq.needs_prefill else "decode_tokens"] += (
                    end - start
                )
            return post(seqs, tokens)

        scheduler.preempt, scheduler.postprocess = counted_preempt, counted_post

    def delta(self, before):
        return {k: v - before[k] for k, v in self.values.items()}


@torch.inference_mode()
def run_batch(engine, counters, selected, count, deadline, *, ignore_eos=True):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = dict(counters.values)
    counters.peak_live_blocks = 0
    started = time.perf_counter()
    ids = [
        engine.add_request(
            request(r), SamplingParams(temperature=0, max_tokens=count, ignore_eos=ignore_eos)
        )
        for r in selected
    ]
    assert [engine.requests[rid]["seq"].num_prompt_tokens for rid in ids] == [
        r["prompt_tokens"] for r in selected
    ]
    completion = {}
    maximum_live = 0
    outcome = "completed"
    while any(rid in engine.requests for rid in ids):
        if time.perf_counter() - started >= deadline:
            outcome = "deadline_exceeded"
            for rid in ids:
                if rid in engine.requests:
                    engine.cancel(rid)
            break
        events = engine.step_batch()
        maximum_live = max(maximum_live, len(engine.scheduler.block_manager.used_block_ids))
        for event in events:
            if event["finished"]:
                completion[event["request_id"]] = time.perf_counter() - started
    results = [engine.pop_result(rid) for rid in ids]
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    assert not engine.requests and all(
        b.ref_count == 0 for b in engine.scheduler.block_manager.blocks
    )
    if outcome == "completed" and ignore_eos:
        assert all(
            len(r["token_ids"]) == count and r["finish_reason"] == "max_tokens" for r in results
        ), [(len(r["token_ids"]), r["finish_reason"]) for r in results]
    assert all(r["finish_reason"] != "max_model_length" for r in results)
    return dict(
        outcome=outcome,
        ids=[r["id"] for r in selected],
        prompt_tokens=[r["prompt_tokens"] for r in selected],
        requested_output_tokens=count,
        seconds=seconds,
        tokens=sum(len(r["token_ids"]) for r in results),
        completed_requests=len(completion),
        completion_seconds=[completion.get(rid) for rid in ids],
        completed_by_60s=sum(t <= 60 for t in completion.values()),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        peak_live_blocks=max(maximum_live, counters.peak_live_blocks),
        counters=counters.delta(before),
        requests=results,
    )


def summarize(trials):
    completed = [t for t in trials if t["outcome"] == "completed"]
    seconds = sum(t["seconds"] for t in trials)
    result = dict(
        attempted_requests=sum(len(t["ids"]) for t in trials),
        completed_requests=sum(t["completed_requests"] for t in trials),
        deadline_batches=sum(t["outcome"] != "completed" for t in trials),
        total_seconds=seconds,
        completed_by_60s=sum(t["completed_by_60s"] for t in trials),
        counters={k: sum(t["counters"][k] for t in trials) for k in trials[0]["counters"]},
        peak_allocated_mib=max(t["peak_allocated_bytes"] for t in trials) / 2**20,
        peak_live_blocks=max(t["peak_live_blocks"] for t in trials),
    )
    result["fully_completed_batch_metrics"] = aggregate(completed) if completed else None
    result["delivered_tokens_per_second_including_deadlines"] = (
        sum(t["tokens"] for t in trials) / seconds
    )
    # A clean whole-cell throughput is only defined if every submitted request finished.
    result["tokens_per_second"] = (
        sum(t["tokens"] for t in trials) / seconds if not result["deadline_batches"] else None
    )
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--deadline", type=float, default=180)
    p.add_argument("--only-case")
    p.add_argument("--main-count", type=int, default=64, choices=(8, 16, 32, 64))
    args = p.parse_args()
    torch.set_num_threads(4)
    fingerprint = source_fingerprint()
    data = frozen_data()
    opts = engine_options(args.variant) | dict(
        max_model_length=8192,
        max_num_sequences=8,
        max_cached_blocks=2048,
        gpu_memory_utilization=0.85,
        max_num_batched_tokens=512,
        max_prefill_chunk_tokens=128,
        awq_prefill_optimized=False,
        awq_prefill_kernel="legacy",
    )
    result = dict(
        complete=False, variant=args.variant, cells={}, normal_eos=[], hardware_start=hardware()
    )

    def save():
        save_report(
            args.output,
            experiment_report(
                result,
                model=ROOT / "artifacts/models/Qwen3-VL-2B-Instruct",
                engine_config=opts,
                workload=dict(
                    protocol=data["protocol"],
                    manifest_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                    prepared_sha256=data["prepared_sha256"],
                    profiles={
                        p: [(r["id"], r["prompt_tokens"], bool(r["image"])) for r in records]
                        for p, records in data["profiles"].items()
                    },
                ),
                measurement=dict(
                    deadline_seconds=args.deadline,
                    output_tokens=[256, 512],
                    clocks_locked=False,
                    cpu_threads=4,
                    vision_cache=False,
                    same_total_gpu_memory_budget=True,
                    same_kv_capacity=False,
                    quality="Normal-EOS long-form samples are diagnostic, not an automatic factual-quality score",
                ),
            ),
        )

    try:
        with MultimodalLLM(ROOT / "artifacts/models/Qwen3-VL-2B-Instruct", **opts) as engine:
            counters = WorkCounters(engine.scheduler)
            capacity = engine.config["max_cached_blocks"]
            result.update(
                actual_engine_config=dict(engine.config),
                memory_profile=engine.runner.memory_profile,
                actual_blocks=capacity,
                actual_token_slots=capacity * 32,
            )
            safe_batch = min(
                8,
                capacity
                // max(
                    math.ceil((r["prompt_tokens"] + 512) / 32) for r in data["profiles"]["7168"]
                ),
            )
            assert safe_batch >= 1
            result["safe_admission_batch"] = safe_batch
            print("CAPACITY", args.variant, capacity, "SAFE_BATCH", safe_batch, flush=True)
            save()
            warmup = run_batch(engine, counters, data["profiles"]["1024"][:8], 32, args.deadline)
            assert warmup["outcome"] == "completed"
            result["warmup"] = warmup
            cases = [
                ("control_1k_b4_o256", "1024", 4, 16, 256),
                ("long_7k_b1_o512", "7168", 1, 2, 512),
                ("cliff_4k_b8_o512", "4096", 8, args.main_count, 512),
                ("mixed_b8_o512", "heterogeneous", 8, 16, 512),
                ("long_7k_b8_o512", "7168", 8, 8, 512),
                ("long_7k_safe_o512", "7168", safe_batch, 8, 512),
                ("control_recheck", "1024", 4, 8, 256),
            ]
            if args.only_case:
                cases = [c for c in cases if c[0] == args.only_case]
                assert cases, "Unknown case"
            for key, profile, batch, count, output_tokens in cases:
                selected = data["profiles"][profile][:count]
                trials = []
                result["cells"][key] = dict(
                    profile=profile,
                    batch=batch,
                    planned_requests=count,
                    output_tokens=output_tokens,
                    trials=trials,
                    complete=False,
                )
                for offset in range(0, count, batch):
                    chunk = selected[offset : offset + batch]
                    print("BEGIN", args.variant, key, offset, flush=True)
                    trial = run_batch(engine, counters, chunk, output_tokens, args.deadline)
                    trials.append(trial)
                    result["cells"][key]["summary"] = summarize(trials)
                    save()
                    print(
                        "WAVE",
                        args.variant,
                        key,
                        offset,
                        trial["outcome"],
                        round(trial["seconds"], 3),
                        trial["counters"],
                        flush=True,
                    )
                    if trial["outcome"] != "completed":
                        # Do not repeatedly spend minutes on the same capacity cliff.
                        result["cells"][key]["unattempted_ids"] = [
                            r["id"] for r in selected[offset + len(chunk) :]
                        ]
                        break
                result["cells"][key]["complete"] = True
                save()
            if not args.only_case:
                for row in data["profiles"]["7168"][:2]:
                    trial = run_batch(engine, counters, [row], 768, args.deadline, ignore_eos=False)
                    result["normal_eos"].append(trial)
                    save()
            result["final_memory_profile"] = engine.runner.memory_profile
            result["compressed_pages"] = (
                engine.runner.kivi_cache.compressed_pages if engine.runner.kivi_cache else 0
            )
            if "kivi" in args.variant:
                assert result["compressed_pages"] > 0
        assert fingerprint == source_fingerprint(), "Sources changed during measurement"
        result.update(complete=True, hardware_end=hardware())
        save()
    except Exception as exc:
        result["failure"] = dict(type=type(exc).__name__, message=str(exc))
        save()
        raise
    print("COMPLETE", args.variant, flush=True)


if __name__ == "__main__":
    main()
