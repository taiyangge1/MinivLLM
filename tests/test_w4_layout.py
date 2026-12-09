"""Storage permutation correctness independently of quantization arithmetic."""

import unittest

import torch

from myvllm.layers.w4_layout import LAYOUTS, repack, repack_model


class W4LayoutTests(unittest.TestCase):
    def test_bytes_roundtrip_and_physical_coordinates(self):
        p = torch.arange(64 * 192, dtype=torch.int64).remainder(251).byte().view(64, 192)
        for name, (nt, kt) in LAYOUTS.items():
            q = repack(p, name)
            torch.testing.assert_close(repack(q, name, inverse=True), p, atol=0, rtol=0)
            self.assertEqual(q.numel(), p.numel())
            for n in [0, 7, 8, 31, 32, 63]:
                for b in [0, 31, 63, 64, 127, 191]:
                    if nt == 1:
                        offset = n * 192 + b
                    elif kt:
                        offset = (
                            n // nt * 192 * nt
                            + b // (kt // 2) * nt * (kt // 2)
                            + n % nt * (kt // 2)
                            + b % (kt // 2)
                        )
                    else:
                        offset = n // nt * 192 * nt + b * nt + n % nt
                    self.assertEqual(q.flatten()[offset].item(), p[n, b].item())

    def test_validation_and_model_repack_is_not_repeatable(self):
        for p, name in [
            (torch.zeros(31, 64, dtype=torch.uint8), "n32"),
            (torch.zeros(32, 63, dtype=torch.uint8), "n8k128"),
            (torch.zeros(32, 64), "row"),
            (torch.zeros(32, 64, dtype=torch.uint8), "missing"),
        ]:
            with self.assertRaises(ValueError):
                repack(p, name)
        from myvllm.layers.linear import ReplicatedLinear

        m = ReplicatedLinear(128, 32, bias=False)
        m.register_parameter("weight", None)
        p = torch.randint(0, 256, (32, 64), dtype=torch.uint8)
        m.register_buffer("qweight", p)
        info = repack_model(m, "n8k128")
        self.assertEqual(info["packed_bytes_before"], info["packed_bytes_after"])
        torch.testing.assert_close(repack(m.qweight, "n8k128", inverse=True), p)
        with self.assertRaises(ValueError):
            repack_model(m, "n8k128")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class W4LayoutGpuTests(unittest.TestCase):
    def test_kernels_with_bias_scales_padding_and_zero_points(self):
        from myvllm.layers import awq_asymmetric_reference as asym
        from myvllm.layers import rtn_reference as sym
        from myvllm.layers.rtn import linear

        torch.manual_seed(1939)
        for group in [32, 64, 128]:
            # Three padded group128 scales exercise odd zero-point nibble count.
            k = 257 if group == 128 else 383
            for asymmetric in [False, True]:
                w = torch.randn(64, k, device="cuda", dtype=torch.float16) * 0.03
                if asymmetric:
                    p, s, z = asym.quantize_weight(w, group)
                    dense = asym.dequantize_weight(p, s, z, k, group)
                else:
                    p, s = sym.quantize_weight(w, group)
                    z = None
                    dense = sym.dequantize_weight(p, s, k, group)
                inverse = torch.rand(k, device="cuda", dtype=torch.float16) + 0.5
                bias = torch.randn(64, device="cuda", dtype=torch.float16) * 0.01
                for m in [0, 1, 2, 4, 9, 128, 129]:
                    x = (torch.randn(m * 2, k, device="cuda", dtype=torch.float16) * 0.1)[::2]
                    expected = torch.nn.functional.linear(
                        (x.float() * inverse.float()).half(), dense, bias
                    )
                    reference = linear(x, p, s, group, bias, input_scales=inverse, zero_points=z)
                    for name in LAYOUTS:
                        actual = linear(
                            x,
                            repack(p, name),
                            s,
                            group,
                            bias,
                            input_scales=inverse,
                            zero_points=z,
                            weight_layout=name,
                        )
                        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
                        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.003)

    def test_blocked_dequantization_partial_tiles(self):
        import triton

        from myvllm.layers import awq_asymmetric_reference as asym
        from myvllm.layers import rtn_reference as sym
        from myvllm.layers.rtn import _dequantize_weight
        from myvllm.layers.w4_layout import layout_spec

        for asymmetric in [False, True]:
            w = torch.randn(64, 257, device="cuda", dtype=torch.float16) * 0.03
            if asymmetric:
                p, s, z = asym.quantize_weight(w)
                expected = asym.dequantize_weight(p, s, z, 257)
            else:
                p, s = sym.quantize_weight(w)
                z = None
                expected = sym.dequantize_weight(p, s, 257)
            for name in LAYOUTS:
                nt, kt = layout_spec(name, 64, p.shape[1] * 2)
                blocks = 8 * triton.cdiv(257, 128) if nt > 1 and kt else triton.cdiv(64 * 257, 1024)
                actual = torch.full_like(expected, float("nan"))
                _dequantize_weight[(blocks,)](
                    repack(p, name),
                    s,
                    z,
                    actual,
                    64,
                    257,
                    p.shape[1] * 2,
                    128,
                    asymmetric,
                    1024,
                    N_TILE=nt,
                    K_TILE=kt,
                )
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_dense_workspace_split_k_and_graph(self):
        from myvllm.layers.rtn import linear
        from myvllm.layers.rtn_reference import dequantize_weight, quantize_weight

        torch.manual_seed(1940)
        p, s = quantize_weight(torch.randn(2048, 2048, device="cuda", dtype=torch.float16) * 0.03)
        dense = dequantize_weight(p, s, 2048)
        workspace = torch.empty(2048 * 2048, device="cuda", dtype=torch.float16)
        for m in [4, 512]:
            x = torch.randn(m, 2048, device="cuda", dtype=torch.float16) * 0.1
            reference = linear(x, p, s, 128, workspace=workspace, split_k=4)
            original = x.clone()
            for name in LAYOUTS:
                x.copy_(original)
                q = repack(p, name)
                f = lambda: linear(x, q, s, 128, workspace=workspace, split_k=4, weight_layout=name)
                torch.testing.assert_close(f(), reference, atol=0, rtol=0)
                f()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = f()
                x.fill_(0.2)
                graph.replay()
                torch.testing.assert_close(
                    out, torch.nn.functional.linear(x, dense), atol=0.002, rtol=0.003
                )
                x.fill_(0.1)
