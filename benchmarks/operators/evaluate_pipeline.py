"""Paired VL acceptance against current default, on all 408 fixed cases."""

import argparse
import statistics
from collections import Counter
from pathlib import Path

import torch

from benchmarks.multimodal.benchmark_pipeline import hardware
from benchmarks.multimodal.evaluate_prefill import TASKS, aggregate, long_workloads, timed
from benchmarks.multimodal.official_scoring import scorer_identity
from benchmarks.multimodal.run_quantization import (
    engine_options,
    request,
    rows,
    score,
    teacher_logits,
)
from myvllm import SamplingParams
from myvllm.layers.linear import LinearBase
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT, experiment_report, save_report, source_fingerprint


def quality_summary(records):
    return {
        t: dict(
            cases=sum(r["task"] == t for r in records),
            token_equal=sum(r["token_ids_equal"] for r in records if r["task"] == t),
            max_nll_delta=max(
                (
                    r["nll_absolute_delta"]
                    for r in records
                    if r["task"] == t and r["nll_absolute_delta"] is not None
                ),
                default=None,
            ),
            scores={
                b: {
                    metric: statistics.mean(
                        r["pair"][b]["scores"][metric] for r in records if r["task"] == t
                    )
                    for metric in next(r["pair"][b]["scores"] for r in records if r["task"] == t)
                }
                for b in ["legacy", "pipeline"]
            },
        )
        for t in TASKS
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--mode", choices=["quality", "batch-quality", "performance", "smoke"], required=True
    )
    p.add_argument("--variant", choices=["awq", "awq_kivi4"], default="awq")
    args = p.parse_args()
    torch.set_num_threads(4)
    fingerprint = source_fingerprint()
    data = rows()
    opts = engine_options(args.variant) | dict(
        max_model_length=2048,
        max_num_sequences=4,
        max_cached_blocks=256,
        max_num_batched_tokens=512,
        max_prefill_chunk_tokens=128,
        awq_prefill_optimized=False,
        awq_prefill_kernel="legacy",
    )
    records = []
    stress = {}
    results = {}

    def save(complete):
        save_report(
            args.output,
            experiment_report(
                dict(
                    complete=complete,
                    records=records,
                    stress=stress,
                    results=results,
                    official_scorers=scorer_identity(),
                ),
                engine_config=opts,
                workload=dict(
                    cases=4 if args.mode == "smoke" else len(data),
                    tasks=TASKS,
                    variant=args.variant,
                ),
                measurement=dict(
                    mode=args.mode,
                    baseline="current default, row, old prefill fusion disabled",
                    candidate="pipeline only",
                    weights_and_quantization_unchanged=True,
                    vision_cache=False,
                    clocks_locked=False,
                    cpu_threads=4,
                ),
            ),
        )

    with MultimodalLLM(ROOT / "artifacts/models/Qwen3-VL-2B-Instruct", **opts) as engine:
        modules = [
            m
            for m in engine.runner.model.modules()
            if isinstance(m, LinearBase) and m.weight is None
        ]

        def toggle(active):
            for m in modules:
                m._awq_prefill_kernel = active

        if args.mode == "batch-quality":
            shape_counts = Counter()

            def hook(role):
                def count(module, inputs):
                    backend = "pipeline" if module._awq_prefill_kernel else "legacy"
                    shape_counts[f"{backend}/{role}/M{inputs[0].shape[0]}"] += 1

                return count

            first = engine.runner.model.model.layers[0].mlp
            handles = [
                getattr(first, role).register_forward_pre_hook(hook(role))
                for role in ["gate_up", "down_proj"]
            ]
            try:
                for task in TASKS:
                    selected = [r for r in data if r["task"] == task]
                    for i in range(0, len(selected), 4):
                        batch = selected[i : i + 4]
                        paired = {}
                        for backend in ["legacy", "pipeline"]:
                            toggle(backend == "pipeline")
                            paired[backend] = engine.generate_batch(
                                [request(r) for r in batch],
                                SamplingParams(
                                    temperature=0, max_tokens=48 if task == "caption" else 16
                                ),
                            )
                        for j, row in enumerate(batch):
                            pair = {
                                b: dict(
                                    text=paired[b][j]["text"],
                                    token_ids=paired[b][j]["token_ids"],
                                    scores=score(row, paired[b][j]["text"]),
                                )
                                for b in paired
                            }
                            records.append(
                                dict(
                                    id=row["id"],
                                    task=task,
                                    pair=pair,
                                    nll_absolute_delta=None,
                                    token_ids_equal=pair["legacy"]["token_ids"]
                                    == pair["pipeline"]["token_ids"],
                                )
                            )
                    results["mlp_shapes"] = dict(shape_counts)
                    print("BATCH_QUALITY", args.variant, task, len(records), flush=True)
                    save(False)
            finally:
                for handle in handles:
                    handle.remove()
            results["quality"] = quality_summary(records)

        if args.mode in ["quality", "smoke"]:
            selected = (
                data
                if args.mode == "quality"
                else [next(r for r in data if r["task"] == t) for t in TASKS]
            )
            for row in selected:
                pair = {}
                for backend in ["legacy", "pipeline"]:
                    toggle(backend == "pipeline")
                    nll, _ = teacher_logits(engine, row, return_logits=False)
                    out = engine.generate(
                        request(row),
                        SamplingParams(
                            temperature=0, max_tokens=48 if row["task"] == "caption" else 16
                        ),
                    )
                    pair[backend] = dict(
                        text=out["text"],
                        token_ids=out["token_ids"],
                        nll=nll,
                        finish_reason=out["finish_reason"],
                        scores=score(row, out["text"]),
                    )
                records.append(
                    dict(
                        id=row["id"],
                        task=row["task"],
                        pair=pair,
                        token_ids_equal=pair["legacy"]["token_ids"]
                        == pair["pipeline"]["token_ids"],
                        nll_absolute_delta=abs(
                            pair["legacy"]["nll"]["nll_sum"] - pair["pipeline"]["nll"]["nll_sum"]
                        ),
                    )
                )
                if len(records) % 50 == 0:
                    print("QUALITY", args.variant, len(records), flush=True)
                    save(False)
            results["quality"] = quality_summary(records)
        if args.mode == "performance":
            batches = []
            for task in TASKS:
                selected = [r for r in data if r["task"] == task]
                batches.extend((task, selected[i : i + 4]) for i in range(0, len(selected), 4))
            for i, backend in enumerate(
                ["legacy", "pipeline", "legacy", "pipeline", "pipeline", "legacy"]
            ):
                toggle(backend == "pipeline")
                hardware_before = hardware()
                trials = []
                for task, batch in batches:
                    trial = timed(engine, batch, 16)
                    trial["task"] = task
                    trials.append(trial)
                record = dict(
                    index=i,
                    backend=backend,
                    warmup=i < 2,
                    summary=aggregate(trials),
                    trials=trials,
                    hardware_before=hardware_before,
                    hardware_after=hardware(),
                )
                records.append(record)
                save(False)
                print("PERFORMANCE", i, backend, record["summary"], flush=True)
            results["performance"] = {
                b: aggregate(
                    [
                        t
                        for rec in records
                        if rec["backend"] == b and not rec["warmup"]
                        for t in rec["trials"]
                    ]
                )
                for b in ["legacy", "pipeline"]
            }
            results["by_task"] = {
                t: {
                    b: aggregate(
                        [
                            trial
                            for rec in records
                            if rec["backend"] == b and not rec["warmup"]
                            for trial in rec["trials"]
                            if trial["task"] == t
                        ]
                    )
                    for b in ["legacy", "pipeline"]
                }
                for t in TASKS
            }
        if args.mode in ["performance", "smoke"]:
            for workload in long_workloads(engine, data):
                trials = []
                for i, b in enumerate(
                    ["legacy", "pipeline", "legacy", "pipeline", "pipeline", "legacy"]
                ):
                    toggle(b == "pipeline")
                    trial = timed(engine, workload["rows"], 32)
                    if i >= 2:
                        trials.append(dict(backend=b, trial=trial))
                stress[workload["name"]] = dict(
                    prompt_tokens=[r["stress_prompt_tokens"] for r in workload["rows"]],
                    trials=trials,
                    summary={
                        b: aggregate([t["trial"] for t in trials if t["backend"] == b])
                        for b in ["legacy", "pipeline"]
                    },
                )
                print("STRESS", workload["name"], flush=True)
                save(False)
        results["memory"] = engine.runner.memory_profile
    assert fingerprint == source_fingerprint()
    save(True)


if __name__ == "__main__":
    main()
