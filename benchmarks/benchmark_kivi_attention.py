"""CUDA Graph operator microbenchmark for mixed packed/residual/current KIVI.

Synthetic tensors isolate attention from model weights and host scheduling.
Independent FP32 attention consumes the actually encoded KV; quantization loss
is therefore excluded from kernel error. Never use this as end-to-end throughput.
"""

import argparse
import hashlib
import inspect
import json
import math
import statistics
from pathlib import Path

import torch
import triton

from myvllm.layers import kivi_attention as kernels
from myvllm.layers.kivi import KiviCache, LayerKiviCache
from myvllm.layers.kivi_reference import dequantize_pages
from myvllm.utils.context import Context


def fixture(heads, kv_heads, dim, *, prefill, batch=4, bits=4, history=None, dtype=torch.float16):
    torch.manual_seed(1729)
    page, group = 32, 32
    query = 128 if prefill else 1
    history = (896 if prefill else 1086) if history is None else history
    length = history + query
    width = triton.cdiv(length, page)
    pages = max(192, width * batch)
    config = dict(
        block_size=page,
        head_dim=dim,
        num_kv_heads=kv_heads,
        world_size=1,
        num_layers=1,
        kv_cache_group_size=group,
        kv_cache_bits=bits,
        kv_cache_residual_tokens=128,
        max_num_sequences=max(8, batch),
        max_num_batched_tokens=max(1024, batch * query),
        kv_cache_direct_write=True,
        kv_cache_metadata_dtype="float16",
    )
    owner = KiviCache(config, dtype, "cuda", pages)
    cache = LayerKiviCache(owner, 0)
    # Fixed permutation checks gathers rather than relying on contiguous pages.
    table = torch.randperm(pages, device="cuda")[: width * batch].reshape(batch, width)
    table_host = table.cpu().tolist()
    original = [
        torch.randn(batch, length, kv_heads, dim, device="cuda", dtype=dtype) for _ in range(2)
    ]

    def step(begin, end):
        writes = [
            (table_host[b][i], max(0, begin - i * page), min(page, end - i * page))
            for b in range(batch)
            for i in range(begin // page, triton.cdiv(end, page))
        ]
        live = {table_host[b][i] for b in range(batch) for i in range(triton.cdiv(end, page))}
        protected = {
            table_host[b][i]
            for b in range(batch)
            for i in range(max(0, (end - 128) // page), triton.cdiv(end, page))
        }
        slots = torch.tensor(
            [
                table_host[b][i // page] * page + i % page
                for b in range(batch)
                for i in range(begin, end)
            ],
            device="cuda",
        )
        owner.prepare(writes, live, protected, slots)
        return protected, slots

    for begin in range(0, history, 128):
        end = min(begin + 128, history)
        protected, slots = step(begin, end)
        raw = [x[:, begin:end].reshape(-1, kv_heads, dim).contiguous() for x in original]
        cache.commit(*raw, Context(is_prefill=True, slot_mapping=slots))
        owner.finish(protected)
    # Materialize the same stored history using independent reconstruction.
    expected = [x.clone() for x in original]
    for b in range(batch):
        for i in range(triton.cdiv(history, page)):
            physical = table_host[b][i]
            if physical not in owner.quantized:
                continue
            for key, packed, scale, lower, out in (
                (True, cache.k_packed, cache.k_scale, cache.k_lower, expected[0]),
                (False, cache.v_packed, cache.v_scale, cache.v_lower, expected[1]),
            ):
                out[b, i * page : (i + 1) * page] = dequantize_pages(
                    packed[physical : physical + 1],
                    scale[physical : physical + 1],
                    lower[physical : physical + 1],
                    bits,
                    group,
                    key=key,
                    dtype=dtype,
                )[0]
    _, slots = step(history, length)
    raw = [x[:, history:].reshape(-1, kv_heads, dim).contiguous() for x in original]
    q = torch.randn(batch * query, heads, dim, device="cuda", dtype=dtype)
    context = Context(
        is_prefill=prefill,
        context_lens=torch.full((batch,), length, device="cuda"),
        block_tables=table.to(torch.int32),
        slot_mapping=slots,
        cu_seqlens_q=torch.arange(batch + 1, device="cuda", dtype=torch.int32) * query,
        max_seqlen_q=query,
    )
    scores = torch.einsum(
        "bqhd,bkhd->bhqk",
        q.reshape(batch, query, heads, dim).float(),
        expected[0].repeat_interleave(heads // kv_heads, dim=2).float(),
    ) / math.sqrt(dim)
    causal = torch.arange(length, device="cuda")[None, :] <= (
        history + torch.arange(query, device="cuda")[:, None]
    )
    weights = scores.masked_fill(~causal, float("-inf")).softmax(-1)
    reference = torch.einsum(
        "bhqk,bkhd->bqhd",
        weights,
        expected[1].repeat_interleave(heads // kv_heads, dim=2).float(),
    ).reshape_as(q)
    return cache, q, context, raw, reference


def launch(
    cache, q, context, raw, *, tile=32, block_n=64, warps=4, stages=3, split=0, specialize=True
):
    owner = cache.owner
    heads, dim = q.shape[1:]
    output = torch.empty_like(q)
    params = (
        cache.k_scale,
        cache.k_lower,
        cache.v_scale,
        cache.v_lower,
        cache.k_float,
        cache.v_float,
        owner.page_map,
        *raw,
        owner.row_map,
        True,
        owner.group_size,
        owner.bits,
    )
    if context.is_prefill:
        fn = lambda: kernels._prefill[
            (triton.cdiv(context.max_seqlen_q, tile), heads, context.context_lens.numel())
        ](
            q,
            cache.k_packed,
            cache.v_packed,
            output,
            context.cu_seqlens_q,
            context.context_lens,
            context.block_tables,
            *params,
            dim**-0.5,
            heads,
            owner.heads,
            dim,
            owner.block_size,
            context.block_tables.shape[1],
            tile,
            block_n,
            SPECIALIZE=specialize,
            num_warps=warps,
            num_stages=stages,
            enable_fp_fusion=True,
        )
    else:
        splits = (
            triton.cdiv(context.block_tables.shape[1] * owner.block_size, split) if split else 1
        )
        partial = (
            torch.empty((q.shape[0], heads, splits, dim + 2), device=q.device) if split else None
        )
        compute = lambda: kernels._decode[(q.shape[0], heads, splits)](
            output,
            q,
            cache.k_packed,
            cache.v_packed,
            context.block_tables,
            context.context_lens,
            *params,
            dim**-0.5,
            heads,
            owner.heads,
            dim,
            owner.block_size,
            context.block_tables.shape[1],
            block_n,
            Partial=partial,
            SPLIT_SIZE=split,
            NUM_SPLITS=splits,
            SPECIALIZE=specialize,
            num_warps=warps,
            num_stages=stages,
            enable_fp_fusion=True,
        )

        def fn():
            kernel = compute()
            if split:
                kernels._decode_reduce[(q.shape[0] * heads,)](
                    output,
                    partial,
                    dim,
                    splits,
                    triton.next_power_of_2(splits),
                    context.context_lens,
                    heads,
                    split,
                    num_warps=4,
                )
            return kernel

    kernel = fn()
    return fn, output, kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--split-sweep", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()
    rows = []
    for model, heads, kv_heads, dim in (("qwen3", 16, 8, 128), ("tinyllama", 32, 4, 64)):
        for prefill in (True, False):
            cache, q, context, raw, reference = fixture(heads, kv_heads, dim, prefill=prefill)
            configs = [(32, 32 if prefill else 64, 4, 3)]
            if args.sweep:
                configs = (
                    [
                        (tile, n, w, stages)
                        for tile in (16, 32, 64)
                        for n in (32, 64)
                        for w in (4, 8)
                        for stages in (1, 3)
                    ]
                    if prefill
                    else [(32, n, w, 3) for n in (16, 32, 64, 128) for w in (4, 8)]
                )
            configs = [(*c, 0) for c in configs]
            if args.split_sweep:
                configs = (
                    [(32 if dim == 128 else 64, 32 if dim == 128 else 64, 4, 1, 0)]
                    if prefill
                    else [(32, 64, w, 3, s) for w in (4, 8) for s in (0, 128, 256, 512)]
                )
            configs = [(*c, True) for c in configs]
            if args.ablation:
                configs = (
                    [
                        (32, 32, 4, 3, 0, False),
                        (32, 32, 4, 1, 0, False),
                        (32, 32, 4, 1, 0, True),
                        (64, 64, 4, 1, 0, True),
                        (32, 32, 4, 3, 0, False),
                    ]
                    if prefill
                    else [
                        (32, 64, 4, 3, 0, False),
                        (32, 64, 4, 3, 256, False),
                        (32, 64, 4, 3, 0, True),
                        (32, 64, 4, 3, 256, True),
                        (32, 64, 4, 3, 0, False),
                    ]
                )
            for tile, n, w, stages, split, specialize in configs:
                try:
                    fn, output, kernel = launch(
                        cache,
                        q,
                        context,
                        raw,
                        tile=tile,
                        block_n=n,
                        warps=w,
                        stages=stages,
                        split=split,
                        specialize=specialize,
                    )
                    torch.cuda.synchronize()
                    torch.testing.assert_close(output.float(), reference, rtol=0.015, atol=0.003)
                    trials = triton.testing.do_bench_cudagraph(fn, rep=10, return_mode="all")
                    row = dict(
                        model=model,
                        prefill=prefill,
                        tile=tile,
                        block_n=n,
                        warps=w,
                        stages=stages,
                        split=split,
                        specialize=specialize,
                        median_us=statistics.median(trials) * 1000,
                        trials_us=[x * 1000 for x in trials],
                        registers=kernel.n_regs,
                        local_bytes=kernel.n_spills * 4,
                        shared_bytes=kernel.metadata.shared,
                        max_abs_error=(output.float() - reference).abs().max().item(),
                    )
                except Exception as exc:
                    row = dict(
                        model=model,
                        prefill=prefill,
                        tile=tile,
                        block_n=n,
                        warps=w,
                        stages=stages,
                        split=split,
                        specialize=specialize,
                        error=str(exc),
                    )
                rows.append(row)
                print(json.dumps(row), flush=True)
            del cache, q, context, raw, reference
            torch.cuda.empty_cache()
    sources = [Path(inspect.getfile(kernels)), Path(inspect.getfile(KiviCache))]
    args.output.write_text(
        json.dumps(
            dict(
                source_files={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                measurement="CUDA Graph replay, warm L2, synthetic operator only, ten event trials",
                results=rows,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
