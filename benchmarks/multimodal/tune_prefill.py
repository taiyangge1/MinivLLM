"""Search VL W4 prefill tiles on actual packed weights, without quality-set tuning."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import triton
from safetensors import safe_open

from benchmarks.multimodal.experimental_prefill import packed_gemm
from myvllm.layers.rtn import linear
from myvllm.utils.experiment import ROOT

TILES = [
    (128, 64, 64, 1, 1),
    (128, 64, 128, 1, 1),
    (128, 64, 128, 2, 1),
    (128, 32, 128, 1, 1),
    (128, 32, 128, 2, 1),
    (64, 64, 128, 2, 1),
]


def timing(fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            fn()
    deadline = time.perf_counter() + 0.2
    while time.perf_counter() < deadline:
        graph.replay()
        torch.cuda.synchronize()
    torch.cuda.synchronize()
    samples = []
    for _ in range(7):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) / 8)
    return dict(median_ms=statistics.median(samples), trials_ms=samples)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(939)
    results = []
    with safe_open(ROOT / "artifacts/awq/qwen3-vl-2b/weights.safetensors", framework="pt") as f:
        for role in [
            "self_attn.qkv_projection",
            "self_attn.o_proj",
            "mlp.gate_up",
            "mlp.down_proj",
        ]:
            prefix = "model.layers.13." + role
            packed, scales, inverse = [
                f.get_tensor(prefix + "." + s).cuda()
                for s in ["qweight", "weight_scales", "input_scales"]
            ]
            inverse = inverse if role.endswith("o_proj") else None
            n, k = packed.shape[0], packed.shape[1] * 2
            for m in [64, 128, 256, 512]:
                x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.1
                y = torch.empty(m, n, device="cuda", dtype=torch.float16)
                partial = torch.empty(48 * 2**20 // 4, device="cuda", dtype=torch.float32)
                reference = linear(x, packed, scales, 128, input_scales=inverse)
                baseline = timing(lambda: linear(x, packed, scales, 128, input_scales=inverse))
                candidates = []
                for bm, bn, bk, stages, splits in TILES:
                    if splits > 1 and splits * m * n > partial.numel():
                        continue

                    def call():
                        return packed_gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                            x,
                            packed,
                            scales,
                            y,
                            inverse,
                            m,
                            n,
                            k,
                            x.stride(0),
                            inverse is not None,
                            bm,
                            bn,
                            bk,
                            num_warps=4,
                            num_stages=stages,
                        )

                    kernel = call()
                    error = float((y.float() - reference.float()).norm() / reference.float().norm())
                    candidates.append(
                        dict(
                            tile=[bm, bn, bk, stages, splits],
                            relative_l2=error,
                            n_regs=kernel.n_regs,
                            n_spills=kernel.n_spills,
                            **timing(call),
                        )
                    )
                best = min(candidates, key=lambda c: c["median_ms"])
                baseline_repeat = timing(
                    lambda: linear(x, packed, scales, 128, input_scales=inverse)
                )
                results.append(
                    dict(
                        role=role,
                        m=m,
                        n=n,
                        k=k,
                        baseline=baseline,
                        baseline_repeat=baseline_repeat,
                        candidates=candidates,
                    )
                )
                args.output.write_text(json.dumps(dict(results=results), indent=2) + "\n")
                print(role, m, "old", round(baseline["median_ms"], 4), "best", best, flush=True)


if __name__ == "__main__":
    main()
