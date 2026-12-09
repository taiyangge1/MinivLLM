"""Real VL AWQ projections: fused W4 GEMM vs bounded dequantize + cuBLAS.

Timing includes dequantization on every invocation, never a persistent FP16 copy.
The fixed calibration artifact is read-only. Operator timings are not throughput.
"""

import argparse
from pathlib import Path

import torch
import triton
from safetensors import safe_open

from benchmarks.benchmark_rtn_linear import timing
from myvllm.layers.rtn import _awq_scale_rows, _dequantize_weight, linear
from myvllm.layers.rtn_reference import dequantize_weight
from myvllm.utils.experiment import ROOT, experiment_report, save_report


def dense_linear(x, packed, scales, workspace, inverse):
    m, k = x.shape
    n = packed.shape[0]
    dense = workspace[: n * k].view(n, k)
    _dequantize_weight[(triton.cdiv(n * k, 1024),)](
        packed, scales, None, dense, n, k, packed.shape[1] * 2, 128, False, 1024
    )
    if inverse is not None:
        scaled = torch.empty_like(x)
        _awq_scale_rows[(triton.cdiv(m * k, 1024),)](x, inverse, scaled, m, k, x.stride(0), 1024)
    else:
        scaled = x
    return torch.nn.functional.linear(scaled, dense)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(939)
    checkpoint = ROOT / "artifacts/awq/qwen3-vl-2b"
    results = []
    with safe_open(checkpoint / "weights.safetensors", framework="pt", device="cpu") as f:
        for role in (
            "self_attn.qkv_projection",
            "self_attn.o_proj",
            "mlp.gate_up",
            "mlp.down_proj",
        ):
            prefix = "model.layers.13." + role
            packed, scales, inverse = [
                f.get_tensor(prefix + "." + name).cuda()
                for name in ("qweight", "weight_scales", "input_scales")
            ]
            # The other three inverses are already applied in producer epilogues.
            inverse = inverse if role.endswith("o_proj") else None
            n, k = packed.shape[0], packed.shape[1] * 2
            weight = dequantize_weight(packed, scales, k)
            workspace = torch.empty(n * k, device="cuda", dtype=torch.float16)
            for m in (64, 128, 192, 256, 384, 512):
                x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.1
                scaled = x if inverse is None else (x.float() * inverse.float()).half()
                expected = torch.nn.functional.linear(scaled, weight)
                fused = lambda: linear(
                    x, packed, scales, 128, input_scales=inverse, workspace=workspace
                )
                optimized = lambda: linear(
                    x,
                    packed,
                    scales,
                    128,
                    input_scales=inverse,
                    workspace=workspace,
                    vl_prefill=True,
                )
                dense = lambda: dense_linear(x, packed, scales, workspace, inverse)
                actual = fused()
                torch.testing.assert_close(dense(), expected, atol=0, rtol=0)
                relative = (actual.float() - expected.float()).norm() / expected.float().norm()
                row = dict(
                    role=role,
                    m=m,
                    n=n,
                    k=k,
                    relative_l2=float(relative),
                    optimized=timing(optimized),
                    fused=timing(fused),
                    dense=timing(dense),
                    fused_repeat=timing(fused),
                )
                results.append(row)
                print(role, m, row["fused"]["median_ms"], row["dense"]["median_ms"], flush=True)
    save_report(
        args.output,
        experiment_report(
            dict(results=results),
            model=ROOT / "artifacts/models/Qwen3-VL-2B-Instruct",
            workload=dict(artifact=str(checkpoint), layer=13, rows=[64, 128, 192, 256, 384, 512]),
            measurement=dict(
                graph=True,
                timing_includes_dequantization=True,
                fp16_weight_shadow=False,
                clocks_locked=False,
                cpu_threads=4,
            ),
        ),
    )


if __name__ == "__main__":
    main()
