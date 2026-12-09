"""Use the same independent dense reference and lifecycle matrix as RTN."""

import os
import unittest

import test_rtn_engine_gpu as rtn_tests
import torch

from myvllm import LLM
from myvllm.utils.context import reset_context, set_context


@unittest.skipUnless(os.getenv("MINIVLLM_AWQ_CHECKPOINT"), "Calibrated AWQ artifact required")
class AwqEngineTests(rtn_tests.RtnEngineTests):
    def config(self, **changes):
        return super().config(**changes) | dict(
            weight_quantization="awq",
            awq_checkpoint=os.environ["MINIVLLM_AWQ_CHECKPOINT"],
        )

    @torch.inference_mode()
    def test_large_batched_prefill_against_reconstructed_weights(self):
        with LLM(
            self.config(
                enable_prefix_caching=False,
                max_num_sequences=8,
                max_num_batched_tokens=1024,
                max_prefill_chunk_tokens=128,
                max_cached_blocks=64,
            )
        ) as engine:
            model = engine.model_runner.model
            if not hasattr(model, "_awq_workspace"):
                self.skipTest("No eligible projections for the new shared-workspace path")
            for batch in (4, 8):
                length = 128
                ids = torch.cat(
                    [
                        torch.arange(100 + row * 23, 100 + row * 23 + length, device="cuda")
                        for row in range(batch)
                    ]
                )

                def rows():
                    try:
                        set_context(
                            True,
                            cu_seqlens_q=torch.arange(batch + 1, device="cuda", dtype=torch.int32)
                            * length,
                            max_seqlen_q=length,
                            slot_mapping=torch.arange(batch * length, device="cuda"),
                            context_lens=torch.full(
                                (batch,), length, device="cuda", dtype=torch.int32
                            ),
                            block_tables=torch.arange(
                                batch * 4, device="cuda", dtype=torch.int32
                            ).reshape(batch, 4),
                            positions=torch.arange(length, device="cuda").repeat(batch),
                        )
                        hidden = model(ids).reshape(batch, length, -1)[:, -1].contiguous()
                        return torch.nn.functional.linear(hidden, model.lm_head.weight).float()
                    finally:
                        reset_context()

                actual = rows()
                with rtn_tests.reconstructed_linears(model):
                    expected = rows()
                relative = (actual - expected).norm() / expected.norm()
                self.assertTrue(torch.isfinite(actual).all())
                self.assertLess(relative.item(), 0.005)
                self.assertTrue(torch.equal(actual.argmax(-1), expected.argmax(-1)))
                print(
                    f"AWQ large prefill M={batch * length} relative_l2={relative:.8f}", flush=True
                )

    @torch.inference_mode()
    def test_producer_fusion_against_unfused_fixed_history(self):
        with LLM(self.config(enable_prefix_caching=False)) as engine:
            model = engine.model_runner.model
            ids = torch.arange(100, 164, device="cuda")

            def rows():
                result = []
                begin = 0
                try:
                    for length in (16, 4, 8, 31, 4, 1):
                        end = begin + length
                        positions = torch.arange(begin, end, device="cuda")
                        set_context(
                            True,
                            cu_seqlens_q=torch.tensor(
                                [0, length], device="cuda", dtype=torch.int32
                            ),
                            max_seqlen_q=length,
                            slot_mapping=positions,
                            context_lens=torch.tensor([end], device="cuda", dtype=torch.int32),
                            block_tables=torch.tensor([[0, 1]], device="cuda", dtype=torch.int32),
                            positions=positions,
                        )
                        hidden = model(ids[begin:end])
                        result.append(
                            torch.nn.functional.linear(hidden[-1:], model.lm_head.weight).float()
                        )
                        begin = end
                finally:
                    reset_context()
                return torch.cat(result)

            actual = rows()
            producers = []
            linears = []
            try:
                for module in model.modules():
                    if getattr(module, "output_scales", None) is not None:
                        producers.append((module, module.output_scales))
                        module.output_scales = None
                    if getattr(module, "input_scale_fused", False):
                        linears.append(module)
                        module.input_scale_fused = False
                expected = rows()
            finally:
                for module, scale in producers:
                    module.output_scales = scale
                for module in linears:
                    module.input_scale_fused = True
            self.assertEqual(len(producers), engine.config["num_layers"] * 3)
            self.assertTrue(torch.isfinite(actual).all() and torch.isfinite(expected).all())
            relative = (
                ((actual - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-12))
                .max()
                .item()
            )
            self.assertLess(relative, 0.005)
            self.assertTrue(torch.equal(actual.argmax(-1), expected.argmax(-1)))
            print(
                f"AWQ producer reference relative_l2={relative:.8f} max_abs={(actual - expected).abs().max().item():.6f}",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
