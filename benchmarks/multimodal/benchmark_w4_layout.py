"""Real AWQ bytes: lossless W4 layout ablation including decode and prefill."""

import argparse
import statistics
import time
from pathlib import Path

import torch
from safetensors import safe_open

from benchmarks.benchmark_rtn_linear import timing
from benchmarks.multimodal.benchmark_pipeline import hardware
from myvllm.layers.rtn import linear
from myvllm.layers.rtn_reference import dequantize_weight
from myvllm.layers.w4_layout import LAYOUTS, repack
from myvllm.utils.experiment import ROOT, experiment_report, save_report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layouts", nargs="+", choices=list(LAYOUTS), default=list(LAYOUTS))
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    if "row" not in args.layouts or args.rounds < 2:
        parser.error("Include row control and at least two rounds")
    torch.set_num_threads(4)
    torch.manual_seed(939)
    records = []
    checkpoint = ROOT / "artifacts/awq/qwen3-vl-2b"
    before = hardware()
    with safe_open(checkpoint / "weights.safetensors", framework="pt", device="cpu") as f:
        for role in [
            "self_attn.qkv_projection",
            "self_attn.o_proj",
            "mlp.gate_up",
            "mlp.down_proj",
        ]:
            prefix = "model.layers.13." + role
            packed, scales, inverse = [
                f.get_tensor(prefix + "." + name).cuda()
                for name in ["qweight", "weight_scales", "input_scales"]
            ]
            inverse = inverse if role.endswith("o_proj") else None
            n, k = packed.shape[0], packed.shape[1] * 2
            weight = dequantize_weight(packed, scales, k)
            workspace = torch.empty(min(n * k, 48 * 2**20 // 2), device="cuda", dtype=torch.float16)
            layouts, pack_ms = {}, {}
            for name in args.layouts:
                torch.cuda.synchronize()
                start = time.perf_counter()
                layouts[name] = repack(packed, name)
                torch.cuda.synchronize()
                pack_ms[name] = (time.perf_counter() - start) * 1000
                assert torch.equal(repack(layouts[name], name, inverse=True), packed)
            for m in [1, 4, 128, 256, 512]:
                x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.1
                scaled = x if inverse is None else (x.float() * inverse.float()).half()
                expected = torch.nn.functional.linear(scaled, weight)
                calls = {
                    name: lambda name=name: linear(
                        x,
                        layouts[name],
                        scales,
                        128,
                        input_scales=inverse,
                        workspace=workspace,
                        split_k=4 if role.endswith("o_proj") else 0,
                        weight_layout=name,
                    )
                    for name in args.layouts
                }
                reference = calls["row"]()
                correct = {}
                for name, call in calls.items():
                    actual = call()
                    relative = float(
                        (actual.float() - expected.float()).norm() / expected.float().norm()
                    )
                    delta = float(
                        (actual.float() - reference.float()).norm() / reference.float().norm()
                    )
                    assert relative < 0.005, (role, m, name, relative)
                    correct[name] = dict(
                        relative_l2=relative,
                        baseline_relative_l2=delta,
                        bitwise_equal=torch.equal(actual, reference),
                    )
                results = {name: [] for name in args.layouts}
                for repeat in range(args.rounds):
                    order = args.layouts if repeat % 2 == 0 else list(reversed(args.layouts))
                    for name in order:
                        results[name].append(timing(calls[name]))
                row = dict(
                    role=role,
                    m=m,
                    n=n,
                    k=k,
                    pack_ms=pack_ms,
                    correctness=correct,
                    timing={
                        name: dict(
                            median_ms=statistics.median(t["median_ms"] for t in trials),
                            trials=trials,
                        )
                        for name, trials in results.items()
                    },
                    hardware=hardware(),
                )
                records.append(row)
                save_report(
                    args.output,
                    experiment_report(
                        dict(complete=False, records=records, hardware_before=before),
                        workload=dict(artifact=str(checkpoint)),
                    ),
                )
                print(
                    role,
                    m,
                    {name: round(v["median_ms"], 4) for name, v in row["timing"].items()},
                    flush=True,
                )
    save_report(
        args.output,
        experiment_report(
            dict(complete=True, records=records, hardware_before=before, hardware_after=hardware()),
            model=ROOT / "artifacts/models/Qwen3-VL-2B-Instruct",
            workload=dict(
                artifact=str(checkpoint), layer=13, rows=[1, 4, 128, 256, 512], layouts=args.layouts
            ),
            measurement=dict(
                graph=True,
                warm_cache=True,
                cpu_threads=4,
                order="forward/reverse",
                rounds=args.rounds,
                timing_includes_repack=False,
                persistent_weight_multiplier=1,
                baseline_dispatch_unchanged=True,
            ),
        ),
    )


if __name__ == "__main__":
    main()
