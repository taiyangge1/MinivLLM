import unittest

import torch

from myvllm.layers.attention import paged_attention_decode, paged_attention_prefill
from myvllm.layers.kivi import KiviCache, LayerKiviCache
from myvllm.layers.kivi_reference import dequantize_pages, quantize_pages
from myvllm.utils.context import Context


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class KiviKernelTests(unittest.TestCase):
    def test_split_graph_short_context_bypass_and_threshold(self):
        from benchmarks.benchmark_kivi_attention import fixture

        for bits in (2, 4):
            for length in (129, 256, 257, 512):
                with self.subTest(bits=bits, length=length):
                    cache, q, context, raw, reference = fixture(
                        4, 2, 128, prefill=False, batch=2, bits=bits, history=length - 1
                    )
                    context.block_tables = torch.nn.functional.pad(
                        context.block_tables, (0, 64 - context.block_tables.shape[1]), value=-1
                    )
                    context.context_lens[1] = 0
                    reference[1].zero_()
                    for _ in range(2):
                        cache.attention(q, context, 128**-0.5, 4, *raw)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = cache.attention(q, context, 128**-0.5, 4, *raw)
                    graph.replay()
                    torch.testing.assert_close(output.float(), reference, rtol=0.015, atol=0.003)

    def test_split_decode_reference_nonpower_splits_graph_and_empty_ranges(self):
        from benchmarks.benchmark_kivi_attention import fixture

        for bits in (2, 4):
            for dim in (64, 128):
                for dtype in (torch.float16, torch.bfloat16, torch.float32):
                    with self.subTest(bits=bits, dim=dim, dtype=dtype):
                        cache, q, context, raw, reference = fixture(
                            4, 2, dim, prefill=False, batch=2, bits=bits, dtype=dtype
                        )
                        # Five splits, reduced through an eight-lane padded tile.
                        context.context_lens[1] = 0
                        reference[1].zero_()
                        actual = cache.attention(q, context, dim**-0.5, 4, *raw)
                        tolerance = (
                            dict(rtol=0.03, atol=0.006)
                            if dtype == torch.bfloat16
                            else (
                                dict(rtol=0.015, atol=0.003)
                                if dtype == torch.float16
                                else dict(rtol=2e-5, atol=1e-5)
                            )
                        )
                        torch.testing.assert_close(actual.float(), reference, **tolerance)
                        # Match graph capture's capacity upper bound, including
                        # inactive splits beyond the actual context length.
                        context.block_tables = torch.nn.functional.pad(
                            context.block_tables, (0, 64 - context.block_tables.shape[1]), value=-1
                        )
                        for _ in range(2):
                            actual = cache.attention(q, context, dim**-0.5, 4, *raw)
                        torch.cuda.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            actual = cache.attention(q, context, dim**-0.5, 4, *raw)
                        graph.replay()
                        torch.testing.assert_close(actual.float(), reference, **tolerance)
                        context.context_lens.zero_()
                        graph.replay()
                        self.assertEqual(actual.count_nonzero().item(), 0)
                        context.context_lens[0] = 1087
                        graph.replay()
                        torch.testing.assert_close(actual.float(), reference, **tolerance)

    def test_specialized_prefill_long_history_and_partial_page_boundary(self):
        from benchmarks.benchmark_kivi_attention import fixture

        for bits in (2, 4):
            for dim in (64, 128):
                with self.subTest(bits=bits, dim=dim):
                    cache, q, context, raw, reference = fixture(
                        4, 2, dim, prefill=True, batch=2, bits=bits, history=895
                    )
                    actual = cache.attention(q, context, dim**-0.5, 4, *raw)
                    torch.testing.assert_close(actual.float(), reference, rtol=0.015, atol=0.003)

    def test_encoding_and_fused_attention_against_independent_reference(self):
        torch.manual_seed(901)
        for bits in (4, 2):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                with self.subTest(bits=bits, dtype=dtype):
                    config = dict(
                        kv_cache_direct_write=False,
                        kv_cache_metadata_dtype="float32",
                        block_size=32,
                        head_dim=64,
                        num_kv_heads=2,
                        world_size=1,
                        num_layers=1,
                        kv_cache_group_size=16,
                        kv_cache_bits=bits,
                        kv_cache_residual_tokens=32,
                        max_num_sequences=2,
                        max_num_batched_tokens=160,
                    )
                    cache = KiviCache(config, dtype, "cuda", 6)
                    layer = LayerKiviCache(cache, 0)
                    k = torch.randn(6, 32, 2, 64, device="cuda", dtype=dtype)
                    v = torch.randn_like(k)
                    k[0, :, :, 0] = -3.125  # constant K channel
                    v[0, 0, :, :16] = 2.5  # constant V feature group
                    cache.prepare([(i, 0, 32) for i in range(6)], set(range(6)))
                    layer.store(k.flatten(0, 1), v.flatten(0, 1), torch.arange(192, device="cuda"))
                    cache.finish({5})
                    expected = []
                    for key, x, packed, meta in (
                        (True, k, cache.packed[0, 0], cache.k_meta[:, 0]),
                        (False, v, cache.packed[1, 0], cache.v_meta[:, 0]),
                    ):
                        p, s, z = quantize_pages(x[:5], bits, 16, key=key)
                        self.assertTrue(torch.equal(packed[:5], p))
                        torch.testing.assert_close(meta[0, :5], s, rtol=1e-6, atol=1e-7)
                        torch.testing.assert_close(meta[1, :5], z, rtol=0, atol=0)
                        rebuilt = dequantize_pages(p, s, z, bits, 16, key=key, dtype=dtype)
                        expected.append(torch.cat([rebuilt, x[5:]]))
                    table = torch.tensor(
                        [[3, 0, 5], [3, 1, -1], [-1, -1, -1]], device="cuda", dtype=torch.int32
                    )
                    lengths = torch.tensor([79, 49, 0], device="cuda")
                    q = torch.randn(3, 4, 64, device="cuda", dtype=dtype)
                    context = Context(context_lens=lengths, block_tables=table)
                    actual = layer.attention(q, context, 0.125, 4)
                    ref = paged_attention_decode(q, *expected, table, lengths, 0.125, 4, 2, 64, 32)
                    torch.testing.assert_close(actual, ref, rtol=0.015, atol=0.002)
                    self.assertEqual(actual[2].count_nonzero().item(), 0)
                    cu = torch.tensor([0, 3, 4], device="cuda", dtype=torch.int32)
                    context = Context(
                        is_prefill=True,
                        cu_seqlens_q=cu,
                        max_seqlen_q=3,
                        context_lens=lengths[:2],
                        block_tables=table[:2],
                    )
                    q = torch.randn(4, 4, 64, device="cuda", dtype=dtype)
                    actual = layer.attention(q, context, 0.125, 4)
                    ref = paged_attention_prefill(
                        q, *expected, cu, lengths[:2], table[:2], 0.125, 4, 2, 64, 32, 3
                    )
                    torch.testing.assert_close(actual, ref, rtol=0.015, atol=0.004)
                    # A recycled physical page must ignore previous packed payload.
                    cache.prepare([(3, 0, 1)], {3})
                    slots = torch.tensor([3 * 32, -1], device="cuda")
                    fresh = torch.randn(2, 2, 64, device="cuda", dtype=dtype)
                    layer.store(fresh, fresh, slots)
                    torch.testing.assert_close(
                        cache.floating[0, 0, cache.planner.mapping[3], 0], fresh[0]
                    )
                    self.assertEqual(
                        cache.nbytes,
                        sum(
                            t.numel() * t.element_size()
                            for t in (
                                cache.floating,
                                cache.packed,
                                cache.k_meta,
                                cache.v_meta,
                                cache.page_map,
                            )
                        ),
                    )

    def test_direct_chunks_alias_retiring_slots_and_fp16_metadata(self):
        torch.manual_seed(987)
        for bits in (4, 2):
            for metadata in ("float16", "float32"):
                for dtype in (torch.float16, torch.bfloat16, torch.float32):
                    with self.subTest(bits=bits, metadata=metadata, dtype=dtype):
                        config = dict(
                            block_size=32,
                            head_dim=64,
                            num_kv_heads=2,
                            world_size=1,
                            num_layers=1,
                            kv_cache_group_size=32,
                            kv_cache_bits=bits,
                            kv_cache_residual_tokens=32,
                            max_num_sequences=1,
                            max_num_batched_tokens=96,
                            kv_cache_direct_write=True,
                            kv_cache_metadata_dtype=metadata,
                        )
                        owner = KiviCache(config, dtype, "cuda", 6)
                        cache = LayerKiviCache(owner, 0)
                        self.assertEqual(owner.staging_pages, 2)
                        table = [3, 0, 4, 1, 2, 5]
                        device_table = torch.tensor([table], device="cuda", dtype=torch.int32)
                        k = torch.randn(192, 2, 64, device="cuda", dtype=dtype)
                        v = torch.randn_like(k)
                        for begin, end in ((0, 95), (95, 160), (160, 161)):
                            writes = [
                                (table[i], max(0, begin - i * 32), min(32, end - i * 32))
                                for i in range(begin // 32, (end + 31) // 32)
                            ]
                            protected = set(table[max(0, (end - 32) // 32) : (end + 31) // 32])
                            slots = torch.tensor(
                                [table[i // 32] * 32 + i % 32 for i in range(begin, end)],
                                device="cuda",
                            )
                            # Independent complete cache for this step: old compressed
                            # pages reconstruct, previous residuals and current rows stay raw.
                            expected = [
                                torch.zeros(6, 32, 2, 64, device="cuda", dtype=dtype)
                                for _ in range(2)
                            ]
                            for logical, physical in enumerate(table[: (end + 31) // 32]):
                                for key, raw, rebuilt in (
                                    (True, k, expected[0]),
                                    (False, v, expected[1]),
                                ):
                                    x = raw[logical * 32 : (logical + 1) * 32].reshape(1, 32, 2, 64)
                                    if physical in owner.quantized:
                                        p, s, z = quantize_pages(
                                            x,
                                            bits,
                                            32,
                                            key=key,
                                            metadata_dtype=getattr(torch, metadata),
                                        )
                                        x = dequantize_pages(
                                            p, s, z, bits, 32, key=key, dtype=dtype
                                        )
                                    rebuilt[physical] = x[0]
                            owner.prepare(writes, set(table[: (end + 31) // 32]), protected, slots)
                            q = torch.randn(end - begin, 4, 64, device="cuda", dtype=dtype)
                            lengths = torch.tensor([end], device="cuda")
                            cu = torch.tensor([0, end - begin], device="cuda", dtype=torch.int32)
                            context = Context(
                                is_prefill=True,
                                cu_seqlens_q=cu,
                                max_seqlen_q=end - begin,
                                context_lens=lengths,
                                block_tables=device_table,
                                slot_mapping=slots,
                            )
                            actual = cache.attention(
                                q, context, 0.125, 4, k[begin:end], v[begin:end]
                            )
                            ref = paged_attention_prefill(
                                q,
                                *expected,
                                cu,
                                lengths,
                                device_table,
                                0.125,
                                4,
                                2,
                                64,
                                32,
                                end - begin,
                            )
                            torch.testing.assert_close(actual, ref, rtol=0.002, atol=0.002)
                            pending = owner.pending_pages[:]
                            cache.commit(k[begin:end], v[begin:end], context)
                            owner.finish(protected)
                            for physical in pending:
                                logical = table.index(physical)
                                for key, raw, packed, meta in (
                                    (True, k, owner.packed[0, 0], owner.k_meta[:, 0]),
                                    (False, v, owner.packed[1, 0], owner.v_meta[:, 0]),
                                ):
                                    p, s, z = quantize_pages(
                                        raw[logical * 32 : (logical + 1) * 32].reshape(
                                            1, 32, 2, 64
                                        ),
                                        bits,
                                        32,
                                        key=key,
                                        metadata_dtype=getattr(torch, metadata),
                                    )
                                    self.assertTrue(torch.equal(packed[physical], p[0]))
                                    torch.testing.assert_close(
                                        meta[0, physical], s[0], rtol=0, atol=0
                                    )
                                    torch.testing.assert_close(
                                        meta[1, physical], z[0], rtol=0, atol=0
                                    )
                            for physical in protected:
                                slot = owner.planner.mapping[physical]
                                if slot >= 0:
                                    logical = table.index(physical)
                                    count = min(32, end - logical * 32)
                                    torch.testing.assert_close(
                                        owner.floating[0, 0, slot, :count],
                                        k[logical * 32 : logical * 32 + count],
                                        rtol=0,
                                        atol=0,
                                    )
                        self.assertEqual(
                            owner.nbytes, sum(t.numel() * t.element_size() for t in owner.tensors)
                        )


if __name__ == "__main__":
    unittest.main()
