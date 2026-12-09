"""CUDA Graph operator ablation; compare dispatch with the original RTN kernels.

Warm-cache synthetic tensors isolate linear execution, not model throughput.
The original dispatch remains explicit so regression evidence is reproducible.
"""

import argparse
import statistics
import time
from pathlib import Path

import torch
import triton

from myvllm.layers.rtn import _gemm, _gemv, linear
from myvllm.layers.rtn_reference import dequantize_weight, quantize_weight
from myvllm.utils.experiment import experiment_report, save_report

SHAPES = [
    (4096, 1024),
    (1024, 2048),
    (6144, 1024),
    (1024, 3072),
    (2560, 2048),
    (2048, 2048),
    (11264, 2048),
    (2048, 5632),
]


def legacy(x, packed, scales, output):
    m, k = x.shape
    n = output.shape[1]
    if m <= 8:
        _gemv[(m, n)](
            x,
            packed,
            scales,
            output,
            None,
            k,
            n,
            packed.shape[1] * 2,
            128,
            x.stride(0),
            False,
            triton.next_power_of_2(k),
            num_warps=4,
        )
    else:
        bm = min(128, max(16, triton.next_power_of_2(m)))
        _gemm[(triton.cdiv(m, bm), triton.cdiv(n, 64))](
            x,
            packed,
            scales,
            output,
            None,
            m,
            n,
            k,
            packed.shape[1] * 2,
            128,
            x.stride(0),
            False,
            bm,
            64,
            64,
            num_warps=4,
            num_stages=1,
        )
    return output


def timing(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(20):
            fn()
    # Compilation and laptop power-state transitions must not enter a trial.
    deadline = time.perf_counter() + 0.3
    while time.perf_counter() < deadline:
        graph.replay()
        torch.cuda.synchronize()
    values = []
    for _ in range(10):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / 20)
    return dict(
        median_ms=statistics.median(values),
        min_ms=min(values),
        max_ms=max(values),
        trials_ms=values,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(939)
    rows = []
    with torch.inference_mode():
        for n, k in SHAPES:
            w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.03
            packed, scales = quantize_weight(w)
            dense = dequantize_weight(packed, scales, k)
            for m in (1, 4, 8, 128, 512, 1024):
                x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.1
                output = torch.empty(m, n, device="cuda", dtype=torch.float16)
                reference = torch.nn.functional.linear(x, dense)
                actual = linear(x, packed, scales, 128)
                torch.testing.assert_close(actual, reference, atol=0.002, rtol=0.003)
                row = dict(
                    m=m,
                    n=n,
                    k=k,
                    max_abs_error=(actual - reference).abs().max().item(),
                    old=timing(lambda: legacy(x, packed, scales, output)),
                    new=timing(lambda: linear(x, packed, scales, 128)),
                    fp16=timing(lambda: torch.nn.functional.linear(x, dense)),
                )
                row["old_repeat"] = timing(lambda: legacy(x, packed, scales, output))
                rows.append(row)
                print(m, n, k, row["old"]["median_ms"] / row["new"]["median_ms"], flush=True)
    save_report(
        args.output,
        experiment_report(
            dict(results=rows),
            measurement=dict(
                seed=939,
                timing="CUDA events around 20 CUDA Graph calls, 10 trials",
                pretrial_graph_warmup_seconds=0.3,
                warmup=3,
                caches="warm; no explicit L2 flush",
                reference="FP16 reconstruction of the same encoded weights",
                atol=0.002,
                rtol=0.003,
                scope="synthetic operator ablation, not end-to-end model throughput",
                clocks_locked=False,
            ),
        ),
    )


if __name__ == "__main__":
    main()
