"""One VL engine with independently captured layout Graphs: paired evaluation.

Two packed banks and Graph banks coexist only for order-controlled timings.
Vision, KV, inverse scales and workspace are shared. Combined peak memory is
not a production comparison; evaluate_prefill retains one packed weight bank.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from benchmarks.multimodal.benchmark_pipeline import full_pass, hardware, quality_pass
from benchmarks.multimodal.evaluate_prefill import long_workloads, timed
from benchmarks.multimodal.run_quantization import engine_options, rows
from myvllm.layers.linear import LinearBase
from myvllm.layers.w4_layout import repack_model
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT, experiment_report, save_report, source_fingerprint


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--layout", choices=["n8k128", "n32k128", "n32"], default="n8k128")
    p.add_argument(
        "--variant", choices=["awq", "awq_cal12", "awq_kivi4", "awq_kivi2"], default="awq"
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    fingerprint = source_fingerprint()
    data = rows()
    before = hardware()
    opts = engine_options("awq" if args.variant == "awq_cal12" else args.variant) | dict(
        max_model_length=2048,
        max_num_sequences=4,
        max_cached_blocks=256,
        max_num_batched_tokens=512,
        max_prefill_chunk_tokens=128,
        awq_prefill_optimized=False,
        vision_patch_backend="gemm",
        optimize_inputs=True,
    )
    if args.variant == "awq_cal12":
        opts["awq_checkpoint"] = str(ROOT / "artifacts/awq/qwen3-vl-2b-cal12")
    records = []
    quality = {}
    stress = {}
    profiles = {}
    with MultimodalLLM(
        ROOT / "artifacts/models/Qwen3-VL-2B-Instruct", **(opts | dict(awq_weight_layout="row"))
    ) as e:
        runner = e.runner
        modules = [
            m for m in runner.model.modules() if isinstance(m, LinearBase) and m.weight is None
        ]
        banks = {"row": ([m.qweight for m in modules], runner.graphs, runner.graph_vars)}
        profiles["row"] = dict(
            quantization=dict(runner.weight_quantization_profile), engine_config=dict(e.config)
        )
        info = repack_model(runner.model, args.layout)
        runner.graphs, runner.graph_vars = {}, {}
        runner.capture_cudagraph()
        banks[args.layout] = ([m.qweight for m in modules], runner.graphs, runner.graph_vars)
        profiles[args.layout] = dict(
            quantization=dict(runner.weight_quantization_profile) | dict(runtime_layout=info),
            engine_config=dict(e.config) | dict(awq_weight_layout=args.layout),
        )

        def select(layout):
            weights, runner.graphs, runner.graph_vars = banks[layout]
            for module, weight in zip(modules, weights, strict=True):
                module.qweight = weight
                module._w4_weight_layout = layout
            e.settings = replace(e.settings, awq_weight_layout=layout)
            e.config["awq_weight_layout"] = layout
            runner.config["awq_weight_layout"] = layout
            return e

        print("LOADED both packed/Graph banks with shared vision/KV", flush=True)
        order = ["row", args.layout, "row", args.layout, args.layout, "row"]
        for i, layout in enumerate(order):
            result = dict(
                index=i,
                setting=layout,
                warmup=i < 2,
                hardware_start=hardware(),
                **full_pass(select(layout), data),
                hardware_end=hardware(),
            )
            records.append(result)
            print("PASS", i, layout, result["summary"], flush=True)
        for layout in banks:
            quality[layout] = quality_pass(select(layout), data)
            print("QUALITY", layout, len(quality[layout]), flush=True)
        a = {r["id"]: r["generation_tokens"] for r in quality["row"]}
        b = {r["id"]: r["generation_tokens"] for r in quality[args.layout]}
        changed = [i for i in a if a[i] != b[i]]
        assert not changed, ("Lossless layout changed generation", changed)
        workloads = long_workloads(e, data)
        for w in workloads:
            trials = []
            for i, layout in enumerate(order):
                trial = timed(select(layout), w["rows"], 32)
                if i >= 2:
                    trials.append(dict(setting=layout, trial=trial))
            stress[w["name"]] = dict(
                prompt_tokens=[r["stress_prompt_tokens"] for r in w["rows"]], trials=trials
            )
            print("STRESS", w["name"], flush=True)
    assert fingerprint == source_fingerprint(), "Sources changed during evaluation"
    save_report(
        args.output,
        experiment_report(
            dict(
                complete=True,
                records=records,
                quality=quality,
                changed_generation_ids=changed,
                stress=stress,
                profiles=profiles,
                hardware_before=before,
                hardware_after=hardware(),
            ),
            model=ROOT / "artifacts/models/Qwen3-VL-2B-Instruct",
            engine_config=opts,
            workload=dict(
                variant=args.variant,
                cases=408,
                batch=4,
                performance_output_tokens=16,
                quality_normal_eos=True,
            ),
            measurement=dict(
                order=order,
                warmup_passes=2,
                measured_passes=4,
                two_engines=False,
                shared_vision_and_kv=True,
                packed_banks=2,
                independently_captured_graphs=True,
                memory_not_comparable=True,
                cpu_threads=4,
                clocks_locked=False,
            ),
        ),
    )


if __name__ == "__main__":
    main()
