"""Real-weight pipeline/dequantization ablations, independent of quality data."""

import argparse
import statistics
import time
from pathlib import Path

import torch
import triton

from benchmarks.benchmark_rtn_linear import timing
from benchmarks.multimodal.benchmark_prefill_linear import dense_linear
from benchmarks.operators.experimental_w4 import prefill_gemm
from benchmarks.operators.profile_w4_prefill import fused, load_case, occupancy, resources
from myvllm.layers.rtn_reference import dequantize_weight
from myvllm.utils.experiment import experiment_report, save_report, source_fingerprint

# kernel, BM/BN/BK/stages/warps, half decode, group scale broadcast
CANDIDATES = {
    "dense": ("dense", (128, 64, 64, 1, 4), False, False),
    "baseline": ("old", (128, 64, 64, 1, 4), False, False),
    "stages2": ("old", (128, 64, 64, 2, 4), False, False),
    "bn32": ("old", (128, 32, 64, 1, 4), False, False),
    "bn32_stages2": ("old", (128, 32, 64, 2, 4), False, False),
    "n32_k128": ("old", (128, 32, 128, 1, 4), False, False),
    "n32_k128_stages2": ("old", (128, 32, 128, 2, 4), False, False),
    "n64_k128_stages2": ("old", (128, 64, 128, 2, 4), False, False),
    "m64_stages2": ("old", (64, 64, 64, 2, 4), False, False),
    "scale_only": ("new", (128, 64, 64, 2, 4), False, True),
    "half_only": ("new", (128, 64, 64, 2, 4), True, False),
    "fast_stages1": ("new", (128, 64, 64, 1, 4), True, True),
    "fast_stages2": ("new", (128, 64, 64, 2, 4), True, True),
    "fast_bn32": ("new", (128, 32, 64, 1, 4), True, True),
    "fast_bn32_stages2": ("new", (128, 32, 64, 2, 4), True, True),
    "fast_bn32_k128": ("new", (128, 32, 128, 2, 4), True, True),
    "fast_k128": ("new", (128, 64, 128, 2, 4), True, True),
}


def launch(name, x, y, packed, scales, workspace=None):
    kind, tile, fast, broadcast = CANDIDATES[name]
    if kind == "dense":
        return dense_linear(x, packed, scales, workspace, None)
    tile = (min(tile[0], max(16, triton.next_power_of_2(x.shape[0]))), *tile[1:])
    if kind == "old":
        return fused(x, y, packed, scales, tile)
    bm, bn, bk, stages, warps = tile
    m, k = x.shape
    n = packed.shape[0]
    return prefill_gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        x,
        packed,
        scales,
        y,
        None,
        m,
        n,
        k,
        packed.shape[1] * 2,
        x.stride(0),
        False,
        bm,
        bn,
        bk,
        FAST_DEQUANT=fast,
        BROADCAST_SCALE=broadcast,
        num_stages=stages,
        num_warps=warps,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--names", default="baseline,stages2,bn32,bn32_stages2,dense")
    p.add_argument("--rows", default="128,256")
    p.add_argument("--roles", default="gate_up,down_proj")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--artifacts", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1939)
    fingerprint = source_fingerprint()
    names = args.names.split(",")
    assert all(n in CANDIDATES for n in names)
    records = []
    for role in args.roles.split(","):
        for m in map(int, args.rows.split(",")):
            x, y, packed, scales, workspace = load_case(role, m)
            expected = torch.nn.functional.linear(x, dequantize_weight(packed, scales, x.shape[1]))
            calls = {n: lambda n=n: launch(n, x, y, packed, scales, workspace) for n in names}
            stats, checks = {}, {}
            for name, call in calls.items():
                kernel = call()
                actual = kernel if isinstance(kernel, torch.Tensor) else y
                error = float((actual.float() - expected.float()).norm() / expected.float().norm())
                assert error < 0.005, (role, m, name, error)
                torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.003)
                checks[name] = dict(
                    relative_l2=error, max_absolute_error=float((actual - expected).abs().max())
                )
                if isinstance(kernel, torch.Tensor):
                    stats[name] = dict(path="dequantize_each_call_then_FP16_GEMM")
                    continue
                stats[name] = dict(
                    registers=kernel.n_regs,
                    local_bytes=kernel.n_spills * 4,
                    shared_bytes=kernel.metadata.shared,
                    **occupancy(kernel, CANDIDATES[name][1][-1]),
                )
                if args.artifacts:
                    stats[name] = resources(
                        kernel, CANDIDATES[name][1][-1], args.artifacts, f"{role}-{m}-{name}"
                    )
            if args.capture:
                assert len(calls) == 1
                call = next(iter(calls.values()))
                deadline = time.perf_counter() + 1
                while time.perf_counter() < deadline:
                    call()
                    torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                call()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                records.append(dict(role=role, m=m, resources=stats, correctness=checks))
                continue
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for call in calls.values():
                    call()
            deadline = time.perf_counter() + 1
            while time.perf_counter() < deadline:
                graph.replay()
                torch.cuda.synchronize()
            trials = {name: [] for name in names}
            for repeat in range(args.rounds):
                for name in names if repeat % 2 == 0 else reversed(names):
                    trials[name].append(timing(calls[name]))
            times = {
                name: dict(median_ms=statistics.median(t["median_ms"] for t in ts), trials=ts)
                for name, ts in trials.items()
            }
            row = dict(role=role, m=m, resources=stats, correctness=checks, timing=times)
            records.append(row)
            save_report(args.output, experiment_report(dict(complete=False, records=records)))
            print(role, m, {n: round(t["median_ms"], 4) for n, t in times.items()}, flush=True)
    assert fingerprint == source_fingerprint()
    save_report(
        args.output,
        experiment_report(
            dict(complete=True, records=records),
            workload=dict(seed=1939, layer=13, candidates=CANDIDATES),
            measurement=dict(
                rounds=args.rounds,
                order="forward/reverse",
                clocks_locked=False,
                warm_cache=True,
                graph=not args.capture,
                profiler_capture=args.capture,
            ),
        ),
    )


if __name__ == "__main__":
    main()
