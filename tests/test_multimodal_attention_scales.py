"""Preserve FP16 attention-store then AWQ-scale rounding in every output path."""

import unittest

import torch

from myvllm.layers.attention import (
    flash_attention_prefill,
    paged_attention_decode,
    paged_attention_prefill,
    store_kvcache,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class AttentionScaleTests(unittest.TestCase):
    def test_float_cache_flash_chunk_decode_and_graph(self):
        torch.manual_seed(939)
        q = torch.randn(83, 4, 128, device="cuda").half()
        k = torch.randn(83, 2, 128, device="cuda").half()
        v = torch.randn_like(k)
        cu = torch.tensor([0, 33, 83], device="cuda", dtype=torch.int32)
        lens = torch.tensor([33, 50], device="cuda", dtype=torch.int32)
        table = torch.tensor([[2, 7], [3, 9]], device="cuda", dtype=torch.int32)
        inv = torch.exp(torch.linspace(-2, 2, 512, device="cuda")).half()

        def expected(out):
            return (out.float() * inv.reshape(4, 128).float()).half()

        plain = flash_attention_prefill(q, k, v, cu, 128**-0.5, 4, 2, 128, max_seq_len=50)
        actual = flash_attention_prefill(
            q, k, v, cu, 128**-0.5, 4, 2, 128, max_seq_len=50, output_scales=inv
        )
        torch.testing.assert_close(actual, expected(plain), atol=0, rtol=0)
        kc = torch.zeros(10, 32, 2, 128, device="cuda", dtype=torch.float16)
        vc = torch.zeros_like(kc)
        slots = torch.cat(
            [
                table[i, (torch.arange(n, device="cuda") // 32)] * 32
                + torch.arange(n, device="cuda") % 32
                for i, n in enumerate([33, 50])
            ]
        ).long()
        store_kvcache(k, v, kc, vc, slots, 32)
        plain = paged_attention_prefill(q, kc, vc, cu, lens, table, 128**-0.5, 4, 2, 128, 32, 50)
        actual = paged_attention_prefill(
            q, kc, vc, cu, lens, table, 128**-0.5, 4, 2, 128, 32, 50, output_scales=inv
        )
        torch.testing.assert_close(actual, expected(plain), atol=0, rtol=0)
        q = q[:2].contiguous()

        def decode(s):
            return paged_attention_decode(
                q, kc, vc, table, lens, 128**-0.5, 4, 2, 128, 32, output_scales=s
            )

        plain = decode(None)
        decode(inv)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = decode(inv)
        graph.replay()
        torch.testing.assert_close(actual, expected(plain), atol=0, rtol=0)
        inv.mul_(0.7)
        lens[1] = 0
        plain = decode(None)
        graph.replay()
        torch.testing.assert_close(actual, expected(plain), atol=0, rtol=0)
        self.assertEqual(actual[1].count_nonzero().item(), 0)

    def test_kivi_prefill_nonsplit_short_bypass_long_split_and_graph(self):
        from benchmarks.benchmark_kivi_attention import fixture

        for bits in [2, 4]:
            for prefill in [False, True]:
                for history in [128, 256, 895]:
                    cache, q, ctx, raw, _ = fixture(
                        4, 2, 128, prefill=prefill, batch=2, bits=bits, history=history
                    )
                    inv = torch.exp(torch.linspace(-2, 2, 512, device="cuda")).half()
                    for padded in [False, True]:
                        if padded:
                            ctx.block_tables = torch.nn.functional.pad(
                                ctx.block_tables, (0, 64 - ctx.block_tables.shape[1]), value=-1
                            )
                        cache.output_scales = None
                        plain = cache.attention(q, ctx, 128**-0.5, 4, *raw)
                        cache.output_scales = inv
                        actual = cache.attention(q, ctx, 128**-0.5, 4, *raw)
                        expected = (plain.float() * inv.reshape(4, 128).float()).half()
                        with self.subTest(
                            bits=bits, prefill=prefill, history=history, padded=padded
                        ):
                            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                            cache.attention(q, ctx, 128**-0.5, 4, *raw)
                            torch.cuda.synchronize()
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                actual = cache.attention(q, ctx, 128**-0.5, 4, *raw)
                            graph.replay()
                            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                            if not prefill:
                                lengths = ctx.context_lens.clone()
                                ctx.context_lens[1] = 0
                                cache.output_scales = None
                                plain = cache.attention(q, ctx, 128**-0.5, 4, *raw)
                                cache.output_scales = inv
                                graph.replay()
                                expected = (plain.float() * inv.reshape(4, 128).float()).half()
                                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                                self.assertEqual(actual[1].count_nonzero().item(), 0)
                                ctx.context_lens.copy_(lengths)


if __name__ == "__main__":
    unittest.main()
