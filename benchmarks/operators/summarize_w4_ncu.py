"""Normalize real NCU counters without treating profile times as benchmark results."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

COUNTERS = {
    "duration_seconds": "gpu__time_duration.sum",
    "achieved_occupancy_percent": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "tensor_active_elapsed_percent": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "tensor_active_active_percent": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "issue_active_percent": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "eligible_warps_per_scheduler": "smsp__warps_eligible.avg.per_cycle_active",
    "l1_hit_percent": "l1tex__t_sector_hit_rate.pct",
    "l2_hit_percent": "lts__t_sector_hit_rate.pct",
    "dram_read_bytes": "dram__bytes_read.sum",
    "dram_write_bytes": "dram__bytes_write.sum",
    "dram_bytes_per_second": "dram__bytes.sum.per_second",
    "global_load_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "global_load_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "local_load_sectors": "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "local_store_sectors": "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "shared_bank_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "gpc_clock_hz": "gpc__cycles_elapsed.avg.per_second",
    "instructions": "smsp__inst_executed.sum",
    "wait_per_issue": "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    "math_throttle_per_issue": "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
    "long_scoreboard_per_issue": "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "short_scoreboard_per_issue": "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    "barrier_per_issue": "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
}

SCALES = {
    "nsecond": 1e-9,
    "usecond": 1e-6,
    "msecond": 1e-3,
    "second": 1,
    "Kbyte": 1e3,
    "Mbyte": 1e6,
    "Gbyte": 1e9,
    "Kbyte/second": 1e3,
    "Mbyte/second": 1e6,
    "Gbyte/second": 1e9,
    "Tbyte/second": 1e12,
    "cycle/nsecond": 1e9,
    "cycle/usecond": 1e6,
    "cycle/msecond": 1e3,
}


def summarize(index):
    cases = []
    for case in index["records"]:
        kernels = defaultdict(dict)
        for metric in case.get("metrics", []):
            kernels[metric["ID"]][metric["Metric Name"]] = metric
        summaries = []
        for kernel_id, metrics in kernels.items():
            values = {}
            for key, name in COUNTERS.items():
                metric = metrics.get(name)
                if metric is None or metric["Metric Value"] in ("", "n/a", "N/A"):
                    values[key] = None
                    continue
                values[key] = float(metric["Metric Value"].replace(",", "")) * SCALES.get(
                    metric["Metric Unit"], 1
                )
            requests = values["global_load_requests"]
            values["global_load_sectors_per_request"] = (
                values["global_load_sectors"] / requests if requests else None
            )
            loads, stores = values["local_load_sectors"], values["local_store_sectors"]
            values["local_l1_sector_bytes"] = (
                32 * (loads + stores) if loads is not None and stores is not None else None
            )
            summaries.append(
                dict(
                    id=kernel_id,
                    name=next(iter(metrics.values()))["Kernel Name"],
                    counters=values,
                    percentage_range_warnings={
                        key: value
                        for key, value in values.items()
                        if key.endswith("_percent") and value is not None and not 0 <= value <= 100
                    },
                )
            )
        cases.append(
            dict(
                role=case["role"],
                m=case["m"],
                variant=case["variant"],
                kernels=summaries,
                profiled_kernel_duration_sum_seconds=sum(
                    k["counters"]["duration_seconds"] or 0 for k in summaries
                ),
            )
        )
    return dict(
        complete=bool(index["complete"])
        and all(
            c["kernels"]
            and all(all(v is not None for v in k["counters"].values()) for k in c["kernels"])
            for c in cases
        ),
        metric_names=COUNTERS,
        replay_mode=index["replay_mode"],
        cache_control=index["cache_control"],
        clock_control=index["clock_control"],
        cases=cases,
        notes=[
            "Profile durations are not uninstrumented benchmark latency or model throughput.",
            "Tensor active elapsed is pipe activity relative to elapsed cycles, not FLOPS efficiency.",
            "Local L1 sector bytes are sector traffic, not DRAM spill bytes.",
            "Sectors/request is access granularity, not a universal coalescing efficiency percentage.",
            "Stall ratios use the NCU per_issue_active denominator, not wall-time fractions.",
            "Dense path kernels are separate; their duration sum excludes host and launch gaps.",
            "Out-of-range replay-derived percentages are retained and flagged, not clamped.",
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    result = summarize(json.loads(args.index.read_text()))
    result["input_sha256"] = hashlib.sha256(args.index.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print("complete", result["complete"], "cases", len(result["cases"]))


if __name__ == "__main__":
    main()
