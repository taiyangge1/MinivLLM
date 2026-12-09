"""Frozen real-image/text quality, memory and timing protocol for VL AWQ/KIVI.

Small engineering subset, not an official aggregate benchmark score.
One GPU process per variant. Quality metrics do not require float/quant text
identity; operator correctness is checked separately with reconstructed weights.
"""

import argparse
import json
import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import save_file

from benchmarks.multimodal.official_scoring import official_score, scorer_identity
from myvllm import SamplingParams
from myvllm.layers.awq import sha256
from myvllm.layers.linear import LinearBase
from myvllm.multimodal import MultimodalLLM, MultimodalRequest
from myvllm.utils.experiment import ROOT, experiment_report, save_report, source_fingerprint

HERE = Path(__file__).resolve().parent
VARIANTS = ("float", "awq", "kivi4", "awq_kivi4", "awq_kivi2")


def engine_options(variant):
    opts = dict(
        max_model_length=512,
        max_num_sequences=2,
        max_cached_blocks=32,
        enable_chunked_prefill=True,
        max_prefill_chunk_tokens=128,
        max_num_batched_tokens=256,
        vision_cache_bytes=0,
    )
    if "awq" in variant:
        opts.update(
            weight_quantization="awq", awq_checkpoint=str(ROOT / "artifacts/awq/qwen3-vl-2b")
        )
    if "kivi" in variant:
        opts.update(
            kv_cache_quantization="kivi",
            kv_cache_bits=2 if variant.endswith("2") else 4,
            kv_cache_group_size=32,
            kv_cache_residual_tokens=64,
        )
    return opts


def rows():
    manifest = json.loads((HERE / "data_real/manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if sha256(HERE / "data_real" / name) != digest:
            raise ValueError("Changed fixed data")
    for name, digest in manifest["images"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("Changed real image")
    return [
        json.loads(line) for line in (HERE / "data_real/evaluation.jsonl").read_text().splitlines()
    ]


def request(row):
    return MultimodalRequest(row["text"], ROOT / row["image"] if row.get("image") else None)


def normalize(text):
    text = re.sub(r"[^\w\s]", " ", text.lower())
    digits = dict(
        zip("zero one two three four five six seven eight nine ten".split(), map(str, range(11)))
    )
    return " ".join(digits.get(t, t) for t in text.split() if t not in {"a", "an", "the"})


def token_f1(a, b):
    a, b = normalize(a).split(), normalize(b).split()
    common = sum((Counter(a) & Counter(b)).values())
    return 2 * common / (len(a) + len(b)) if a or b else 1.0


def score(row, text):
    refs = row["references"]
    if row["task"] == "caption":
        return dict(caption_token_f1=max(token_f1(text, r) for r in refs))
    if row["task"] == "text":
        found = re.match(r"\s*([A-D])(?:\b|[.)])", text)
        return dict(option_accuracy=float(bool(found) and found[1] == row["answer"]))
    accuracy = official_score(
        row["task"],
        text,
        refs,
        question_type=row.get("question_type", "unknown"),
        answer_type=row.get("answer_type", "unknown"),
    )
    return dict(official_accuracy=accuracy)


@torch.inference_mode()
def teacher_logits(engine, row, tokens=None, *, return_logits=True):
    tokens = (
        tokens
        if tokens is not None
        else engine.processor.tokenizer.encode(row["answer"], add_special_tokens=False)[:64]
    )
    if not tokens:
        raise ValueError("Empty answer")
    original = engine.runner.sampler
    captured = []
    losses = []

    class Teacher:
        def __call__(self, logits, *args, **kwargs):
            if logits.shape[0] != 1:
                raise ValueError("Teacher scoring requires one active request")
            target = tokens[len(losses)]
            losses.append(
                torch.nn.functional.cross_entropy(
                    logits.float(), torch.tensor([target], device=logits.device), reduction="sum"
                )
            )
            if return_logits:
                captured.append(logits[0].float().cpu())
            return torch.tensor([target], device=logits.device)

    engine.runner.sampler = Teacher()
    try:
        engine.generate(
            request(row), SamplingParams(temperature=0, max_tokens=len(tokens), ignore_eos=True)
        )
    finally:
        engine.runner.sampler = original
    if len(losses) != len(tokens):
        raise ValueError("Reference answer was truncated by context capacity")
    nll = torch.stack(losses).float().cpu()
    return dict(tokens=tokens, nll_sum=nll.sum().item(), answer_tokens=len(tokens)), torch.stack(
        captured
    ) if return_logits else None


@torch.inference_mode()
def run(
    variant,
    output,
    quality=True,
    performance=True,
    backend="gemv",
    checkpoint=None,
    save_logits=False,
):
    torch.set_num_threads(4)
    fingerprint = source_fingerprint()
    work = output.parent / (output.stem + "-tensors")
    work.mkdir(parents=True, exist_ok=True)
    data = rows()
    records, trials = [], []
    options = engine_options(variant)
    if checkpoint is not None:
        if "awq" not in variant:
            raise ValueError("Checkpoint override requires AWQ")
        options["awq_checkpoint"] = str(checkpoint)
    artifact = (
        json.loads((Path(options["awq_checkpoint"]) / "calibration.json").read_text())
        if "awq" in variant
        else None
    )
    with MultimodalLLM(ROOT / "artifacts/models/Qwen3-VL-2B-Instruct", **options) as engine:
        engine.runner.model.visual.patch_embed.use_optimized = backend != "conv3d"
        engine.runner.model.visual.patch_embed.backend = backend
        visual = engine.runner.model.visual
        assert all(p.dtype == torch.float16 for p in visual.parameters())
        assert not any(isinstance(m, LinearBase) for m in visual.modules())
        if quality:
            for row in data:
                nll, logits = teacher_logits(engine, row, return_logits=save_logits)
                if save_logits:
                    save_file(
                        {"logits": logits},
                        str(work / (row["id"].replace(":", "_") + ".safetensors")),
                    )
                result = engine.generate(
                    request(row),
                    SamplingParams(
                        temperature=0, max_tokens=48 if row["task"] == "caption" else 16
                    ),
                )
                records.append(
                    dict(
                        id=row["id"],
                        task=row["task"],
                        answer=row["answer"],
                        text=result["text"],
                        generation_tokens=result["token_ids"],
                        metrics=result["metrics"],
                        finish_reason=result["finish_reason"],
                        question_id=row.get("source", {}).get("question_id"),
                        answer_type=row.get("answer_type", "unknown"),
                        **nll,
                        **score(row, result["text"]),
                    )
                )
                print(variant, row["id"], result["text"], flush=True)
        # Same input/output lengths, no visual cache, one discarded warmup and
        # three synchronized controls. Includes processor and visual encoder.
        selected = [data[0], next(r for r in data if r["task"] == "ocr")]
        if performance:
            for repeat in range(4):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                results = engine.generate_batch(
                    [request(r) for r in selected],
                    SamplingParams(temperature=0, max_tokens=32, ignore_eos=True),
                )
                torch.cuda.synchronize()
                assert all(len(r["token_ids"]) == 32 for r in results)
                seconds = time.perf_counter() - started
                if repeat:
                    trials.append(
                        dict(
                            seconds=seconds,
                            tokens=64,
                            tokens_per_second=64 / seconds,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            requests=[r["metrics"] for r in results],
                        )
                    )
        memory = engine.runner.memory_profile
        kivi = engine.runner.kivi_cache
        compression = (
            dict(
                compressed_pages=kivi.compressed_pages,
                retained_quantized_physical_pages=len(kivi.quantized),
            )
            if kivi
            else None
        )
        if kivi and (quality or performance):
            assert kivi.compressed_pages > 0, "KV compression was never exercised"
        assert all(b.ref_count == 0 for b in engine.scheduler.block_manager.blocks)
    groups = {}
    for task in sorted({r["task"] for r in records}):
        selected = [r for r in records if r["task"] == task]
        n = sum(r["answer_tokens"] for r in selected)
        mean_nll = sum(r["nll_sum"] for r in selected) / n
        metrics = {
            k: statistics.mean(r[k] for r in selected)
            for k in ("caption_token_f1", "option_accuracy", "official_accuracy")
            if k in selected[0]
        }
        groups[task] = dict(
            cases=len(selected),
            answer_tokens=n,
            conditional_nll=mean_nll,
            conditional_perplexity=math.exp(mean_nll),
            **metrics,
        )
    report = experiment_report(
        dict(
            variant=variant,
            vision_patch_backend=backend,
            results=records,
            groups=groups,
            trials=trials,
            memory_profile=memory,
            compression=compression,
            awq_calibration=artifact,
            official_scorers=scorer_identity(),
            performance=dict(
                median_seconds=statistics.median(t["seconds"] for t in trials),
                median_tokens_per_second=statistics.median(t["tokens_per_second"] for t in trials),
            )
            if trials
            else None,
        ),
        model=ROOT / "artifacts/models/Qwen3-VL-2B-Instruct",
        engine_config=options,
        workload=dict(
            protocol="vl-quantization-official200-v2",
            manifest_sha256=sha256(HERE / "data_real/manifest.json"),
            calibration_sha256=sha256(HERE / "data_real/calibration.jsonl"),
            evaluation_sha256=sha256(HERE / "data_real/evaluation.jsonl"),
            fixed_engineering_subset=True,
            quality_max_tokens=dict(caption=48, others=16),
            teacher_answer_max_tokens=64,
        ),
        measurement=dict(
            warmup=1,
            repeats=3,
            performance_output_tokens=64,
            includes_initialization=False,
            vision_cache=False,
            timing="processor+copies+vision+prefill+decode+synchronized completion",
            clocks_locked=False,
        ),
    )
    assert fingerprint == source_fingerprint(), "Code changed during measurement"
    save_report(output, report)
    print("SAVED", output, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--performance-only", action="store_true")
    p.add_argument("--quality-only", action="store_true")
    p.add_argument("--awq-checkpoint", type=Path)
    p.add_argument("--save-logits", action="store_true")
    p.add_argument("--patch-backend", choices=("gemv", "gemm", "conv3d"), default="gemv")
    a = p.parse_args()
    run(
        a.variant,
        a.output,
        not a.performance_only,
        not a.quality_only,
        a.patch_backend,
        a.awq_checkpoint,
        a.save_logits,
    )


if __name__ == "__main__":
    main()
