"""All fixed VL datasets: quality, full-subset fixed-token performance and long contexts.

The 408 retained cases cover VQAv2/TextVQA (200 each), COCO/ARC (4 each),
not entire upstream datasets. Quality is batch1; fixed-output performance is
batch4, with one complete warmup pass. Long contexts are explicit synthetic
padding stress cases, separate from official quality scores.
"""

import argparse
import hashlib
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

from benchmarks.multimodal.benchmark_latency import stages
from benchmarks.multimodal.official_scoring import scorer_identity
from benchmarks.multimodal.run_quantization import (
    engine_options,
    request,
    rows,
    score,
    teacher_logits,
)
from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM
from myvllm.multimodal.inputs import processor_inputs
from myvllm.utils.experiment import ROOT, experiment_report, save_report, source_fingerprint

TASKS = ("caption", "text", "vqa", "ocr")
VARIANTS = ("float", "awq_cal12", "awq", "kivi4", "awq_kivi4", "awq_kivi2")


def aggregate(trials):
    requests = [r for t in trials for r in t["requests"]]
    seconds = sum(t["seconds"] for t in trials)
    tokens = sum(t["tokens"] for t in trials)
    ttft = sorted(r["metrics"]["ttft_total_ms"] for r in requests)
    tpot = [r["metrics"]["tpot_ms"] for r in requests if len(r["token_ids"]) > 1]
    return dict(
        requests=len(requests),
        output_tokens=tokens,
        seconds=seconds,
        tokens_per_second=tokens / seconds,
        requests_per_second=len(requests) / seconds,
        ttft_median_ms=statistics.median(ttft),
        ttft_subset_p95_ms=ttft[math.ceil(0.95 * len(ttft)) - 1] if len(ttft) >= 30 else None,
        tpot_median_ms=statistics.median(tpot) if tpot else None,
        peak_allocated_mib=max(t["peak_allocated_bytes"] for t in trials) / 2**20,
    )


def timed(engine, selected, count):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    results = engine.generate_batch(
        [request(r) for r in selected],
        SamplingParams(temperature=0, max_tokens=count, ignore_eos=True),
    )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    assert all(len(r["token_ids"]) == count for r in results)
    return dict(
        ids=[r["id"] for r in selected],
        seconds=seconds,
        tokens=count * len(results),
        requests=results,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )


def long_workloads(engine, data):
    representatives = [next(r for r in data if r["task"] == task) for task in TASKS]
    workloads = []
    for target in (1024, 1536):
        padded = []
        for row in representatives:
            candidate = dict(row, id=f"stress-{target}-" + row["id"])
            filler = engine.processor.tokenizer.encode(
                " Background information. The sky is blue. The road is long.",
                add_special_tokens=False,
            )
            base = processor_inputs(engine.processor, request(row))["input_ids"].numel()
            extra = max(0, target - base)
            candidate["text"] = (
                "Unrelated background (ignore it): "
                + engine.processor.tokenizer.decode((filler * (extra // len(filler) + 1))[:extra])
                + "\nQuestion: "
                + row["text"]
            )
            actual = processor_inputs(engine.processor, request(candidate))["input_ids"].numel()
            assert target <= actual < 1900, (target, actual)
            candidate["stress_prompt_tokens"] = actual
            padded.append(candidate)
        for batch in (1, 4):
            for kind in ("text", "mixed"):
                selected = [padded[1]] if kind == "text" else [padded[2]]
                if batch == 4:
                    selected = (
                        [dict(selected[0], id=selected[0]["id"] + f"-{i}") for i in range(4)]
                        if kind == "text"
                        else padded
                    )
                workloads.append(dict(name=f"{kind}_{target}_b{batch}", rows=selected))
    return workloads


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--backend", choices=("legacy", "optimized"), default="optimized")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--performance-only", action="store_true")
    p.add_argument("--profile-only", action="store_true")
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--patch-backend", choices=("gemv", "gemm"), default="gemm")
    p.add_argument("--legacy-inputs", action="store_true")
    p.add_argument("--weight-layout", choices=("row", "n8k128", "n32k128", "n32"), default="row")
    args = p.parse_args()
    torch.set_num_threads(4)
    fingerprint = source_fingerprint()
    data = rows()
    opts = engine_options("awq" if args.variant == "awq_cal12" else args.variant)
    opts.update(
        max_model_length=2048,
        max_num_sequences=4,
        max_cached_blocks=256,
        max_num_batched_tokens=args.budget,
        max_prefill_chunk_tokens=args.chunk,
        vision_patch_backend=args.patch_backend,
        optimize_inputs=not args.legacy_inputs,
        awq_prefill_optimized=args.backend == "optimized",
        awq_weight_layout=args.weight_layout,
    )
    if args.variant == "awq_cal12":
        opts["awq_checkpoint"] = str(ROOT / "artifacts/awq/qwen3-vl-2b-cal12")
    quality, performance, stress = [], {}, {}
    with MultimodalLLM(ROOT / "artifacts/models/Qwen3-VL-2B-Instruct", **opts) as engine:
        workloads = long_workloads(engine, data)
        representatives = [next(r for r in data if r["task"] == task) for task in TASKS]
        for row in representatives:
            timed(engine, [row], 16)
        if args.profile_only:
            timed(engine, representatives, 16)
            timed(engine, workloads[5]["rows"], 32)
            timed(engine, workloads[-1]["rows"], 32)
            ledger = defaultdict(lambda: dict(exclusive_ms=0.0, inclusive_ms=0.0, calls=0))
            torch.cuda.cudart().cudaProfilerStart()
            with stages(engine, ledger), torch.cuda.nvtx.range("vl/workload"):
                timed(engine, representatives, 16)
                timed(engine, workloads[5]["rows"], 32)
                timed(engine, workloads[-1]["rows"], 32)
            torch.cuda.cudart().cudaProfilerStop()
            save_report(
                args.output,
                experiment_report(
                    dict(
                        stages=dict(ledger),
                        profile_representatives=[r["id"] for r in representatives],
                        stress=workloads[-1],
                    ),
                    engine_config=opts,
                ),
            )
            return
        if not args.performance_only:
            for row in data:
                nll, _ = teacher_logits(engine, row, return_logits=False)
                result = engine.generate(
                    request(row),
                    SamplingParams(
                        temperature=0, max_tokens=48 if row["task"] == "caption" else 16
                    ),
                )
                quality.append(
                    dict(
                        id=row["id"],
                        task=row["task"],
                        text=result["text"],
                        generation_tokens=result["token_ids"],
                        finish_reason=result["finish_reason"],
                        metrics=result["metrics"],
                        **nll,
                        **score(row, result["text"]),
                    )
                )
                if len(quality) % 50 == 0:
                    print("QUALITY", args.variant, len(quality), flush=True)
        for task in TASKS:
            selected = [r for r in data if r["task"] == task]
            batches = [selected[i : i + 4] for i in range(0, len(selected), 4)]
            # Warm every actual batch shape, not only two representative images.
            for batch in batches:
                timed(engine, batch, 16)
            trials = []
            for batch in batches:
                trials.append(timed(engine, batch, 16))
            performance[task] = dict(
                summary=aggregate(trials),
                trials=trials,
                warmup_requests=len(selected),
                measured_requests=len(selected),
            )
            print("PERFORMANCE", args.variant, task, performance[task]["summary"], flush=True)
        for workload in workloads:
            selected = workload["rows"]
            timed(engine, selected, 32)
            trials = [timed(engine, selected, 32) for _ in range(3)]
            stress[workload["name"]] = dict(
                prompt_tokens=[r["stress_prompt_tokens"] for r in selected],
                rows=selected,
                summary=aggregate(trials),
                trials=trials,
            )
            print(
                "STRESS",
                args.variant,
                workload["name"],
                stress[workload["name"]]["summary"],
                flush=True,
            )
        memory = engine.runner.memory_profile
    groups = {}
    for task in TASKS:
        selected = [r for r in quality if r["task"] == task]
        if selected:
            tokens = sum(r["answer_tokens"] for r in selected)
            metric = (
                "caption_token_f1"
                if task == "caption"
                else "option_accuracy"
                if task == "text"
                else "official_accuracy"
            )
            groups[task] = dict(
                cases=len(selected),
                **{metric: statistics.mean(r[metric] for r in selected)},
                conditional_nll=sum(r["nll_sum"] for r in selected) / tokens,
            )
    assert source_fingerprint() == fingerprint, "Sources changed during evaluation"
    report = experiment_report(
        dict(
            variant=args.variant,
            backend=args.backend,
            quality=quality,
            groups=groups,
            performance=performance,
            stress=stress,
            memory_profile=memory,
            official_scorers=scorer_identity(),
            float32_matmul_precision=torch.get_float32_matmul_precision(),
        ),
        model=ROOT / "artifacts/models/Qwen3-VL-2B-Instruct",
        engine_config=opts,
        workload=dict(
            protocol="vl-w4-prefill-all-fixed-v1",
            counts={t: sum(r["task"] == t for r in data) for t in TASKS},
            evaluation_sha256=hashlib.sha256(
                (Path(__file__).parent / "data_real/evaluation.jsonl").read_bytes()
            ).hexdigest(),
            full_upstream_datasets=False,
        ),
        measurement=dict(
            cpu_threads=4,
            vision_cache=False,
            clocks_locked=False,
            performance_output_tokens=16,
            batch=4,
            full_warmup_passes=1,
            full_measured_passes=1,
            stress_output_tokens=32,
            stress_repeats=3,
            includes_initialization=False,
            quality_teacher_nll_recomputed=not args.performance_only,
            percentiles_scope="Descriptive across this fixed subset, not service SLA or repeated-runtime confidence",
        ),
    )
    save_report(args.output, report)
    print("SAVED", args.output, groups, flush=True)


if __name__ == "__main__":
    main()
