"""Fixed VL latency controls and synchronized, exclusive NVTX stage diagnosis.

Stage-instrumented runs are separate from ordinary timing trials. For Nsight,
use --capture-range=cudaProfilerApi --cuda-graph-trace=node and --capture.
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch

from benchmarks.multimodal.run_quantization import engine_options, request, rows
from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT, source_fingerprint


@contextmanager
def stages(engine, ledger):
    originals, stack = [], []

    def install(owner, attr, label):
        original = getattr(owner, attr)
        originals.append((owner, attr, original))

        def wrapped(*args, **kwargs):
            name = label(*args, **kwargs) if callable(label) else label
            torch.cuda.synchronize()
            frame = [time.perf_counter(), 0.0]
            stack.append(frame)
            try:
                with torch.cuda.nvtx.range("vl/" + name):
                    result = original(*args, **kwargs)
                    torch.cuda.synchronize()
                return result
            finally:
                elapsed = time.perf_counter() - frame[0]
                stack.pop()
                ledger[name]["exclusive_ms"] += (elapsed - frame[1]) * 1000
                ledger[name]["inclusive_ms"] += elapsed * 1000
                ledger[name]["calls"] += 1
                if stack:
                    stack[-1][1] += elapsed

        setattr(owner, attr, wrapped)

    install(engine.processor, "apply_chat_template", "processor")
    install(engine.runner, "prepare", "vision_transfer_fusion")
    install(engine.runner.model.visual, "forward", "vision_encoder")
    install(engine.runner.model.visual.patch_embed, "forward", "vision_patch")
    install(engine.runner, "prepare_prefill", "prefill_pack")
    install(engine.runner, "prepare_decode", "decode_pack")
    install(
        engine.runner,
        "run_model",
        lambda ids, prefill: "prefill_model" if prefill else "decode_model",
    )
    install(
        engine.runner,
        "run",
        lambda seqs, prefill, *a, **kw: "prefill_step" if prefill else "decode_step",
    )
    try:
        yield
    finally:
        for owner, attr, original in reversed(originals):
            setattr(owner, attr, original)


def run(args):
    torch.set_num_threads(4)
    fingerprint = source_fingerprint()
    data = rows()
    selected = [data[0], next(r for r in data if r["task"] == "ocr")]
    options = engine_options(args.variant)
    if args.checkpoint:
        options["awq_checkpoint"] = str(args.checkpoint.resolve())
    params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
    trials, tokens = [], None
    with MultimodalLLM(ROOT / "artifacts/models/Qwen3-VL-2B-Instruct", **options) as engine:
        for index in range(args.warmup + args.repeats):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            results = engine.generate_batch([request(r) for r in selected], params)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            current = [r["token_ids"] for r in results]
            assert all(len(t) == 32 for t in current)
            if tokens is None:
                tokens = current
            assert current == tokens, "Nondeterministic fixed workload"
            if index >= args.warmup:
                trials.append(
                    dict(
                        seconds=seconds,
                        tokens_per_second=64 / seconds,
                        requests=[r["metrics"] for r in results],
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    )
                )
        ledger = defaultdict(lambda: dict(exclusive_ms=0.0, inclusive_ms=0.0, calls=0))
        if args.capture:
            torch.cuda.cudart().cudaProfilerStart()
        start = time.perf_counter()
        with stages(engine, ledger), torch.cuda.nvtx.range("vl/workload"):
            measured = engine.generate_batch([request(r) for r in selected], params)
        torch.cuda.synchronize()
        instrumented_ms = (time.perf_counter() - start) * 1000
        if args.capture:
            torch.cuda.cudart().cudaProfilerStop()
        assert [r["token_ids"] for r in measured] == tokens
    assert source_fingerprint() == fingerprint, "Source changed during measurement"
    summary = dict(
        tokens_per_second=statistics.median(t["tokens_per_second"] for t in trials),
        batch_ms=1000 * statistics.median(t["seconds"] for t in trials),
        ttft_ms=statistics.median(r["ttft_total_ms"] for t in trials for r in t["requests"]),
        tpot_ms=statistics.median(r["tpot_ms"] for t in trials for r in t["requests"]),
        peak_allocated_mib=max(t["peak_allocated_bytes"] for t in trials) / 2**20,
    )
    report = dict(
        variant=args.variant,
        checkpoint=str(args.checkpoint),
        source_sha256=fingerprint,
        device=torch.cuda.get_device_name(),
        engine_options=options,
        workload_ids=[r["id"] for r in selected],
        output_tokens=tokens,
        measurement=dict(
            warmup=args.warmup,
            repeats=args.repeats,
            cpu_threads=4,
            clocks_locked=False,
            stage_run_separate=True,
            ttft_summary="median across requests and repeats",
        ),
        summary=summary,
        trials=trials,
        stages=dict(ledger),
        instrumented_ms=instrumented_ms,
        unassigned_ms=instrumented_ms - sum(v["exclusive_ms"] for v in ledger.values()),
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(summary=summary, stages=dict(ledger)), indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--variant", choices=("float", "awq", "kivi4", "awq_kivi4", "awq_kivi2"), required=True
    )
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--capture", action="store_true")
    args = p.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        p.error("Positive warmup and repeats required")
    run(args)


if __name__ == "__main__":
    main()
