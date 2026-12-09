"""Nsight Systems CUDA/NVTX workload and SQLite GPU-stage accounting for VL.

Launch under nsys with --capture-range=cudaProfilerApi --cuda-graph-trace=node.
Each measured phase is synchronized; stage GPU totals are sums, not wall time.
Raw reports stay in ignored artifacts or /tmp.
"""

import argparse
import hashlib
import json
import sqlite3
import time
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import torch

from benchmarks.multimodal.run_quantization import VARIANTS, engine_options, request, rows
from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT, source_fingerprint


@contextmanager
def phases(engine):
    originals = []

    def wrap(fn, name):
        @wraps(fn)
        def call(*args, **kw):
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range("vl/" + name):
                result = fn(*args, **kw)
                torch.cuda.synchronize()
            return result

        return call

    # Vision includes input transfers and the floating encoder/mergers. Steps
    # include scheduler, input preparation, decoder, KV and sampling overhead.
    targets = [
        (engine.runner, "prepare", "vision_and_transfer"),
        (engine.processor, "apply_chat_template", "processor"),
    ]
    for owner, attr, label in targets:
        fn = getattr(owner, attr)
        originals.append((owner, attr, fn))
        setattr(owner, attr, wrap(fn, label))
    original = engine.runner.run

    def run(seqs, prefill, *a, **kw):
        return wrap(original, "prefill" if prefill else "decode")(seqs, prefill, *a, **kw)

    originals.append((engine.runner, "run", original))
    engine.runner.run = run
    try:
        yield
    finally:
        for owner, attr, fn in reversed(originals):
            setattr(owner, attr, fn)


def record(variant, backend, output):
    fingerprint = source_fingerprint()
    data = rows()
    selected = [data[0], next(r for r in data if r["task"] == "ocr")]
    with MultimodalLLM(
        ROOT / "artifacts/models/Qwen3-VL-2B-Instruct", **engine_options(variant)
    ) as engine:
        engine.runner.model.visual.patch_embed.use_optimized = backend == "gemv"
        params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
        engine.generate_batch([request(r) for r in selected], params)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        start = time.perf_counter()
        with phases(engine), torch.cuda.nvtx.range("vl/workload"):
            engine.generate_batch([request(r) for r in selected], params)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        torch.cuda.cudart().cudaProfilerStop()
    assert fingerprint == source_fingerprint()
    output.write_text(
        json.dumps(
            dict(
                variant=variant,
                backend=backend,
                source_sha256=fingerprint,
                profiled_seconds=elapsed,
                output_tokens=64,
            ),
            indent=2,
        )
        + "\n"
    )


def analyze(path, output):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    strings = dict(conn.execute("select id,value from StringIds"))
    ranges = []
    for r in conn.execute("select * from NVTX_EVENTS where end is not null"):
        name = r["text"] or strings.get(r["textId"], "")
        if name.startswith("vl/"):
            ranges.append(dict(name=name, start=r["start"], end=r["end"]))
    workload = next(r for r in ranges if r["name"] == "vl/workload")
    stages = defaultdict(lambda: dict(gpu_ms=0.0, gpu_events=0, kernels=0, copies=0, wall_ms=0.0))
    for r in ranges:
        if r["name"] != "vl/workload":
            stages[r["name"]]["wall_ms"] += (r["end"] - r["start"]) / 1e6
    names = defaultdict(lambda: [0, 0.0])
    outside = 0
    tables = {r[0] for r in conn.execute("select name from sqlite_master where type='table'")}
    for table, kind in [
        ("CUPTI_ACTIVITY_KIND_KERNEL", "kernel"),
        ("CUPTI_ACTIVITY_KIND_MEMCPY", "copy"),
        ("CUPTI_ACTIVITY_KIND_MEMSET", "memset"),
    ]:
        if table not in tables:
            continue
        for r in conn.execute("select * from " + table):
            if not workload["start"] <= r["start"] <= workload["end"]:
                continue
            owners = [
                s
                for s in ranges
                if s["name"] != "vl/workload" and s["start"] <= r["start"] and r["end"] <= s["end"]
            ]
            stage = (
                min(owners, key=lambda s: s["end"] - s["start"])["name"] if owners else "unassigned"
            )
            outside += stage == "unassigned"
            ms = (r["end"] - r["start"]) / 1e6
            s = stages[stage]
            s["gpu_ms"] += ms
            s["gpu_events"] += 1
            s[kind + "_ms"] = s.get(kind + "_ms", 0.0) + ms
            s["kernels"] += kind == "kernel"
            s["copies"] += kind == "copy"
            name = (
                strings[r["demangledName"]]
                if kind == "kernel"
                else (f"copy_kind_{r['copyKind']}" if kind == "copy" else kind)
            )
            names[name][0] += 1
            names[name][1] += ms
    conn.close()
    total = sum(s["gpu_ms"] for s in stages.values())
    for s in stages.values():
        s["gpu_percent"] = 100 * s["gpu_ms"] / total if total else 0
    result = dict(
        wall_ms=(workload["end"] - workload["start"]) / 1e6,
        gpu_sum_ms=total,
        stages=dict(stages),
        unassigned_events=outside,
        top_gpu_events=[
            dict(name=n, count=v[0], gpu_ms=v[1])
            for n, v in sorted(names.items(), key=lambda kv: kv[1][1], reverse=True)[:20]
        ],
        sqlite_sha256=hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest(),
    )
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS, default="awq_kivi4")
    p.add_argument("--patch-backend", choices=("conv3d", "gemv"), default="gemv")
    p.add_argument("--sqlite", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.sqlite:
        analyze(a.sqlite, a.output)
    else:
        record(a.variant, a.patch_backend, a.output)


if __name__ == "__main__":
    main()
