import unittest

import torch

from myvllm.layers.awq_asymmetric_reference import dequantize_weight, quantize_weight
from myvllm.layers.rtn import linear


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class AsymmetricGpuTests(unittest.TestCase):
    def test_gemv_gemm_tails_stride_bias_and_inline_scale(self):
        torch.manual_seed(939)
        for group in (32, 64, 128):
            for m, n, k in [(m, 73, 137) for m in (1, 2, 3, 4, 7, 8, 9, 127, 128, 129)] + [
                (1, 1024, 3072),
                (4, 2048, 5632),
                (128, 1024, 3072),
                (512, 256, 1024),
            ]:
                with self.subTest(group=group, m=m, n=n, k=k):
                    x = torch.randn(m * 2, k, device="cuda", dtype=torch.float16)[::2] * 0.1
                    # Preserve the noncontiguous row stride after scaling.
                    x = torch.cat([x, x], dim=0)[::2]
                    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.03 + 0.01
                    w[0] = 0
                    p, s, z = quantize_weight(w, group)
                    inv = torch.exp(torch.linspace(-2, 2, k, device="cuda")).half()
                    bias = torch.randn(n, device="cuda", dtype=torch.float16) * 0.01
                    dense = dequantize_weight(p, s, z, k, group)
                    for inverse in (None, inv):
                        ref = torch.nn.functional.linear(
                            (x.float() * inverse.float()).half() if inverse is not None else x,
                            dense,
                            bias,
                        )
                        out = linear(x, p, s, group, bias, inverse, z)
                        torch.testing.assert_close(out, ref, atol=0.002, rtol=0.003)
                    self.assertEqual(linear(x[:0], p, s, group, zero_points=z).shape, (0, n))

    def test_graph_reads_mutated_weights_zeros_scales_and_activations(self):
        for m in (1, 2, 3, 7, 8, 128):
            x = torch.randn(m, 256, device="cuda", dtype=torch.float16) * 0.1
            p, s, z = quantize_weight(
                torch.randn(65, 256, device="cuda", dtype=torch.float16) * 0.03
            )
            inv = torch.ones(256, device="cuda", dtype=torch.float16)
            linear(x, p, s, 128, input_scales=inv, zero_points=z)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = linear(x, p, s, 128, input_scales=inv, zero_points=z)
            p.bitwise_xor_(0x11)
            z.bitwise_xor_(0x11)
            s.mul_(0.9)
            inv.mul_(0.9)
            x.mul_(0.7)
            graph.replay()
            dense = dequantize_weight(p, s, z, 256)
            ref = torch.nn.functional.linear((x.float() * inv.float()).half(), dense)
            torch.testing.assert_close(out, ref, atol=0.002, rtol=0.003)
        with self.assertRaises(ValueError):
            linear(x, p, s, 128, zero_points=z.int())
        with self.assertRaises(ValueError):
            linear(x, p, s, 128, zero_points=z[:, :0])

    def test_tensorcore_ptx_is_present(self):
        from myvllm.layers.rtn import _gemm

        x = torch.randn(4, 256, device="cuda", dtype=torch.float16)
        p, s, z = quantize_weight(torch.randn(64, 256, device="cuda", dtype=torch.float16) * 0.03)
        y = torch.empty(4, 64, device="cuda", dtype=torch.float16)
        compiled = _gemm[(1, 1)](
            x,
            p,
            s,
            y,
            None,
            4,
            64,
            256,
            256,
            128,
            256,
            False,
            16,
            64,
            128,
            num_warps=4,
            num_stages=2,
            ZeroPoints=z,
            ASYMMETRIC=True,
        )
        self.assertIn("mma.sync", compiled.asm["ptx"])
        print(
            f"asymmetric Tensor Core PTX verified, registers={compiled.n_regs}, shared={compiled.metadata.shared}",
            flush=True,
        )
