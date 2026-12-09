import unittest

import torch

from myvllm.layers.rtn import linear
from myvllm.layers.rtn_reference import dequantize_weight, quantize_weight


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class AwqGpuTests(unittest.TestCase):
    def test_fused_inverse_against_dense_reference_and_graph(self):
        torch.manual_seed(939)
        for group in (32, 64, 128):
            for m in (1, 2, 3, 7, 8, 9, 127, 128, 129):
                with self.subTest(group=group, m=m):
                    n, k = 73, 137
                    x = torch.randn(m * 2, k, device="cuda", dtype=torch.float16)[::2]
                    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.03
                    inv = torch.exp(torch.linspace(-2, 2, k, device="cuda")).half()
                    bias = torch.randn(n, device="cuda", dtype=torch.float16) * 0.01
                    p, s = quantize_weight(w, group)
                    dense = dequantize_weight(p, s, k, group)

                    def reference():
                        return torch.nn.functional.linear(
                            (x.float() * inv.float()).half(), dense, bias
                        )

                    actual = linear(x, p, s, group, bias, inv)
                    torch.testing.assert_close(actual, reference(), atol=0.002, rtol=0.003)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        y = linear(x, p, s, group, bias, inv)
                    x.mul_(0.7)
                    graph.replay()
                    torch.testing.assert_close(y, reference(), atol=0.002, rtol=0.003)
        with self.assertRaises(ValueError):
            linear(
                x,
                p,
                s,
                group,
                input_scales=torch.ones(k * 2, device="cuda", dtype=torch.float16)[::2],
            )

    def test_producer_epilogues_preserve_fp16_rounding_and_graph(self):
        from myvllm.layers.activation import SiluAndMul
        from myvllm.layers.layernorm import RMSNorm

        torch.manual_seed(171)
        for m, k in ((1, 137), (4, 1024), (128, 2048)):
            for kind in ("norm", "activation"):
                with self.subTest(m=m, k=k, kind=kind):
                    x = torch.randn(
                        m, k if kind == "norm" else 2 * k, device="cuda", dtype=torch.float16
                    )
                    inverse = torch.exp(torch.linspace(-2, 2, k, device="cuda")).half()
                    producer = (
                        RMSNorm(torch.randn(k, device="cuda").half())
                        if kind == "norm"
                        else SiluAndMul()
                    )

                    def legacy(value):
                        if kind == "norm":
                            z = value.float()
                            norm = (
                                z * torch.rsqrt(z.square().mean(-1, keepdim=True) + producer.eps)
                            ).half()
                            result = norm * producer.weight
                        else:
                            gate, up = value.chunk(2, -1)
                            result = torch.nn.functional.silu(gate.float()).half() * up
                        return (result.float() * inverse.float()).half()

                    def compiled_legacy():
                        saved = producer.output_scales
                        producer.output_scales = None
                        try:
                            original = producer(x)
                        finally:
                            producer.output_scales = saved
                        return (original.float() * inverse.float()).half()

                    producer.output_scales = inverse
                    torch.testing.assert_close(compiled_legacy(), legacy(x), atol=0.002, rtol=0.003)
                    torch.testing.assert_close(producer(x), compiled_legacy(), atol=0, rtol=0)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        y = producer(x)
                    x.mul_(0.7)
                    inverse.mul_(0.9)
                    graph.replay()
                    torch.testing.assert_close(y, compiled_legacy(), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
