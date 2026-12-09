"""Isolated W4 MLP prefill diagnosis, separate from multimodal model reports.

Compiler resources and CUDA occupancy APIs do not need profiling permissions.
Achieved occupancy, Tensor Core utilization and memory transactions require NCU.
The forced fused path at M512 is an ablation; production uses dense workspace.
"""

import argparse
import ctypes
import hashlib
import re
import statistics
import subprocess
import time
from pathlib import Path

import torch
import triton
from safetensors import safe_open

from benchmarks.benchmark_rtn_linear import timing
from benchmarks.multimodal.benchmark_pipeline import hardware
from benchmarks.multimodal.benchmark_prefill_linear import dense_linear
from myvllm.layers.rtn import _gemm
from myvllm.layers.rtn_reference import dequantize_weight
from myvllm.utils.experiment import ROOT, experiment_report, save_report, source_fingerprint

TILES = {
    "baseline": (128, 64, 64, 1, 4),
    "half_m": (64, 64, 64, 1, 4),
    "half_n": (128, 32, 64, 1, 4),
    "half_n_stages2": (128, 32, 64, 2, 4),
    "stages_2": (128, 64, 64, 2, 4),
    "k_128": (128, 64, 128, 1, 4),
    "warps_8": (128, 64, 64, 1, 8),
}


def occupancy(kernel, warps):
    """Driver-calculated theoretical resident blocks, not achieved occupancy."""
    cuda = ctypes.CDLL("libcuda.so.1")
    fn = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor
    fn.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    fn.restype = ctypes.c_int
    blocks = ctypes.c_int()
    rc = fn(
        ctypes.byref(blocks), ctypes.c_void_p(kernel.function), warps * 32, kernel.metadata.shared
    )
    if rc:
        raise RuntimeError(f"cuOccupancyMaxActiveBlocksPerMultiprocessor failed: {rc}")
    props = torch.cuda.get_device_properties(0)
    return dict(
        active_blocks_per_sm=blocks.value,
        theoretical_active_warps=blocks.value * warps,
        maximum_warps_per_sm=props.max_threads_per_multi_processor // 32,
        theoretical_occupancy_percent=blocks.value
        * warps
        * 32
        / props.max_threads_per_multi_processor
        * 100,
        achieved_occupancy_percent=None,
    )


def resources(kernel, warps, artifact_dir, label):
    ptx = kernel.asm["ptx"]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for suffix in ["ptx", "cubin"]:
        path = artifact_dir / (label + "." + suffix)
        value = kernel.asm[suffix]
        path.write_bytes(value if isinstance(value, bytes) else value.encode())
        paths[suffix] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sass = subprocess.run(
        ["/usr/local/cuda-12.3/bin/nvdisasm", str(artifact_dir / (label + ".cubin"))],
        capture_output=True,
        text=True,
    )
    sass_path = artifact_dir / (label + ".sass")
    sass_path.write_text(sass.stdout if sass.returncode == 0 else sass.stderr)
    paths["sass"] = dict(
        path=str(sass_path),
        sha256=hashlib.sha256(sass_path.read_bytes()).hexdigest(),
        returncode=sass.returncode,
    )
    return dict(
        registers_per_thread=kernel.n_regs,
        triton_n_spills=kernel.n_spills,
        static_local_bytes_per_thread=kernel.n_spills * 4,
        shared_bytes_per_cta=kernel.metadata.shared,
        static_ptx_mma_count=len(re.findall(r"\bmma\.sync", ptx)),
        static_ptx_cp_async_count=len(re.findall(r"\bcp\.async", ptx)),
        static_sass_local_load_count=len(re.findall(r"\bLDL\b", sass.stdout))
        if sass.returncode == 0
        else None,
        static_sass_local_store_count=len(re.findall(r"\bSTL\b", sass.stdout))
        if sass.returncode == 0
        else None,
        artifacts=paths,
        **occupancy(kernel, warps),
    )


def load_case(role, m):
    checkpoint = ROOT / "artifacts/awq/qwen3-vl-2b"
    with safe_open(checkpoint / "weights.safetensors", framework="pt", device="cpu") as f:
        prefix = "model.layers.13.mlp." + role
        packed, scales = [
            f.get_tensor(prefix + "." + name).cuda() for name in ["qweight", "weight_scales"]
        ]
    n, k = packed.shape[0], packed.shape[1] * 2
    x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.1
    y = torch.empty(m, n, device="cuda", dtype=torch.float16)
    workspace = torch.empty(n * k, device="cuda", dtype=torch.float16)
    return x, y, packed, scales, workspace


def fused(x, y, p, s, tile):
    bm, bn, bk, stages, warps = tile
    m, k = x.shape
    n = p.shape[0]
    return _gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        x,
        p,
        s,
        y,
        None,
        m,
        n,
        k,
        k,
        128,
        x.stride(0),
        False,
        bm,
        bn,
        bk,
        num_warps=warps,
        num_stages=stages,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["diagnose", "capture"], default="diagnose")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--artifacts", type=Path, default=ROOT / "artifacts/profiles/w4-prefill-operator"
    )
    p.add_argument("--role", choices=["gate_up", "down_proj"], default="gate_up")
    p.add_argument("--m", type=int, choices=[128, 256, 512], default=128)
    p.add_argument("--variant", choices=[*TILES, "dense"], default="baseline")
    p.add_argument("--rounds", type=int, default=4)
    args = p.parse_args()
    if args.rounds < 2:
        p.error("Use at least two forward/reverse rounds")
    torch.set_num_threads(4)
    torch.manual_seed(1939)
    fingerprint = source_fingerprint()
    before = hardware()
    if args.mode == "capture":
        x, y, packed, scales, workspace = load_case(args.role, args.m)
        call = (
            (lambda: dense_linear(x, packed, scales, workspace, None))
            if args.variant == "dense"
            else (lambda: fused(x, y, packed, scales, TILES[args.variant]))
        )
        for _ in range(3):
            call()
        warm_deadline = time.perf_counter() + 1.0
        while time.perf_counter() < warm_deadline:
            call()
            torch.cuda.synchronize()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range("w4/" + args.role + "/" + str(args.m) + "/" + args.variant):
            call()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        save_report(
            args.output,
            experiment_report(
                dict(complete=True, role=args.role, m=args.m, variant=args.variant),
                measurement=dict(profiler_capture=True, capture_warmup_seconds=1.0),
            ),
        )
        return
    records = []
    for role in ["gate_up", "down_proj"]:
        for m in [128, 256, 512]:
            x, y, packed, scales, workspace = load_case(role, m)
            n, k = packed.shape[0], x.shape[1]
            expected = torch.nn.functional.linear(x, dequantize_weight(packed, scales, k))
            correct = {}
            stats = {}
            calls = {}
            for name, tile in TILES.items():
                kernel = fused(x, y, packed, scales, tile)
                relative = float((y.float() - expected.float()).norm() / expected.float().norm())
                assert relative < 0.005, (role, m, name, relative)
                correct[name] = dict(
                    relative_l2=relative,
                    max_absolute_error=float((y.float() - expected.float()).abs().max()),
                )
                stats[name] = resources(kernel, tile[-1], args.artifacts, f"{role}-{m}-{name}")
                calls[name] = lambda tile=tile: fused(x, y, packed, scales, tile)
            calls["dense"] = lambda: dense_linear(x, packed, scales, workspace, None)
            torch.testing.assert_close(calls["dense"](), expected, atol=0, rtol=0)
            warm_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(warm_graph):
                for _ in range(8):
                    calls["baseline"]()
            deadline = time.perf_counter() + 1.0
            while time.perf_counter() < deadline:
                warm_graph.replay()
                torch.cuda.synchronize()
            times = {name: [] for name in calls}
            for repeat in range(args.rounds):
                order = list(calls) if repeat % 2 == 0 else list(reversed(calls))
                for name in order:
                    times[name].append(timing(calls[name]))
            row = dict(
                role=role,
                m=m,
                n=n,
                k=k,
                production_path="dense" if m >= 512 else "baseline",
                correctness=correct,
                resources=stats,
                timing={
                    name: dict(median_ms=statistics.median(t["median_ms"] for t in v), trials=v)
                    for name, v in times.items()
                },
                minimum_io_bytes=dict(
                    fused=x.numel() * 2 + packed.numel() + scales.numel() * 2 + y.numel() * 2,
                    dense=x.numel() * 2
                    + packed.numel()
                    + scales.numel() * 2
                    + y.numel() * 2
                    + 4 * n * k,
                ),
                hardware=hardware(),
            )
            records.append(row)
            print(
                role,
                m,
                {name: round(v["median_ms"], 4) for name, v in row["timing"].items()},
                flush=True,
            )
            save_report(
                args.output,
                experiment_report(dict(complete=False, records=records, hardware_before=before)),
            )
    assert source_fingerprint() == fingerprint
    save_report(
        args.output,
        experiment_report(
            dict(complete=True, records=records, hardware_before=before, hardware_after=hardware()),
            model=ROOT / "artifacts/models/Qwen3-VL-2B-Instruct",
            workload=dict(
                checkpoint="artifacts/awq/qwen3-vl-2b",
                layer=13,
                group_size=128,
                layout="row",
                producer_inverse_fused=True,
                seed=1939,
                tiles=TILES,
            ),
            measurement=dict(
                graph=True,
                cpu_threads=4,
                clocks_locked=False,
                order="forward/reverse",
                rounds=args.rounds,
                common_graph_warmup_seconds=1.0,
                timing_includes_dense_dequant=True,
                warm_cache=True,
                compiler_spill_definition="Triton n_spills = CUDA CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES / 4; not dynamic spill traffic",
                occupancy="CUDA driver theoretical only",
                hardware_counters_available=False,
            ),
        ),
    )


if __name__ == "__main__":
    main()
