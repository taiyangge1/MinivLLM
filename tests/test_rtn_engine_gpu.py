"""Model-level kernel error is measured against the same reconstructed weights.

Quality loss against the original checkpoint is evaluated separately on fixed data.
"""

import gc
import os
import unittest
from contextlib import contextmanager

import torch

from myvllm import LLM, SamplingParams
from myvllm.layers.linear import LinearBase
from myvllm.layers.rtn_reference import dequantize_weight
from myvllm.utils.context import reset_context, set_context


@contextmanager
def reconstructed_linears(model):
    saved = []
    try:
        for module in model.modules():
            if isinstance(module, LinearBase) and module.weight is None:
                if hasattr(module, "weight_zero_points"):
                    from myvllm.layers.awq_asymmetric_reference import (
                        dequantize_weight as asym_dense,
                    )

                    dense = asym_dense(
                        module.qweight,
                        module.weight_scales,
                        module.weight_zero_points,
                        module.qweight.shape[1] * 2,
                        module.weight_group_size,
                    )
                else:
                    dense = dequantize_weight(
                        module.qweight,
                        module.weight_scales,
                        module.qweight.shape[1] * 2,
                        module.weight_group_size,
                    )
                saved.append((module, module._linear))

                def make_forward(weight, inverse):
                    def forward(x, bias):
                        if inverse is not None:
                            x = (x.float() * inverse.float()).half()
                        return torch.nn.functional.linear(x, weight, bias)

                    return forward

                inverse = (
                    None
                    if getattr(module, "input_scale_fused", False)
                    else getattr(module, "input_scales", None)
                )
                module._linear = make_forward(dense, inverse)
        yield
    finally:
        for module, fn in saved:
            module._linear = fn


@unittest.skipUnless(
    torch.cuda.is_available() and os.getenv("MINIVLLM_TEST_MODEL"), "CUDA and local model required"
)
class RtnEngineTests(unittest.TestCase):
    def config(self, **changes):
        return (
            dict(
                model_name_or_path=os.environ["MINIVLLM_TEST_MODEL"],
                dtype="float16",
                weight_quantization="rtn",
                weight_group_size=128,
                block_size=32,
                max_model_length=192,
                max_num_sequences=2,
                max_num_batched_tokens=64,
                max_prefill_chunk_tokens=32,
                max_cached_blocks=16,
                enable_chunked_prefill=True,
                enable_prefix_caching=True,
                enforce_eager=True,
            )
            | changes
        )

    def tearDown(self):
        reset_context()
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def test_fixed_history_logits_against_reconstructed_weights(self):
        with LLM(self.config(enable_prefix_caching=False)) as engine:
            model = engine.model_runner.model
            ids = torch.tensor(list(range(100, 164)), device="cuda")

            def rows():
                result = []
                begin = 0
                try:
                    for length in (16, 4, 8, 31, 4, 1):
                        end = begin + length
                        pos = torch.arange(begin, end, device="cuda")
                        set_context(
                            True,
                            cu_seqlens_q=torch.tensor(
                                [0, length], device="cuda", dtype=torch.int32
                            ),
                            max_seqlen_q=length,
                            slot_mapping=pos,
                            context_lens=torch.tensor([end], device="cuda", dtype=torch.int32),
                            block_tables=torch.tensor([[0, 1]], device="cuda", dtype=torch.int32),
                            positions=pos,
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
            with reconstructed_linears(model):
                expected = rows()
            self.assertTrue(torch.isfinite(actual).all())
            self.assertTrue(torch.isfinite(expected).all())
            # Unused byte-token embeddings can produce an exactly zero reference.
            # Zero/zero is not an execution NaN; any nonzero error must still fail.
            relative = (
                ((actual - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-12))
                .max()
                .item()
            )
            self.assertLess(relative, 0.005)
            self.assertTrue(torch.equal(actual.argmax(-1), expected.argmax(-1)))
            print(
                f"RTN model reference relative_l2={relative:.8f} max_abs={(actual - expected).abs().max().item():.6f}",
                flush=True,
            )
            profile = engine.model_runner.memory_profile["weight_quantization"]
            self.assertEqual(profile["quantized_layers"], engine.config["num_layers"] * 4)
            self.assertFalse(profile["dense_weight_shadow"])
            self.assertTrue(
                all(m.weight is None for m in model.modules() if isinstance(m, LinearBase))
            )

    def test_batched_tensorcore_eager_and_graph_padding(self):
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        expected = {}
        for eager in (True, False):
            with LLM(
                self.config(
                    enforce_eager=eager,
                    max_num_sequences=8,
                    max_num_batched_tokens=1024,
                    max_prefill_chunk_tokens=128,
                    max_cached_blocks=48,
                    enable_prefix_caching=False,
                )
            ) as engine:
                for batch in (3, 4, 7, 8):
                    prompts = [list(range(100 + i * 80, 165 + i * 80)) for i in range(batch)]
                    actual = engine.generate(prompts, params)["token_ids"]
                    if eager:
                        expected[batch] = actual
                    else:
                        self.assertEqual(actual, expected[batch])
                    self.assertFalse(
                        any(b.ref_count for b in engine.scheduler.block_manager.blocks)
                    )
            del engine
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()

    def test_eager_graph_prefix_cancel_and_kivi_composition(self):
        params = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)
        prompt = list(range(100, 165))
        for kv in (None, "kivi"):
            reference = None
            for eager in (True, False):
                with self.subTest(kv=kv, eager=eager):
                    config = self.config(
                        enforce_eager=eager,
                        kv_cache_quantization=kv,
                        kv_cache_group_size=32,
                        kv_cache_residual_tokens=32,
                    )
                    with LLM(config) as engine:
                        cold = engine.generate([prompt], params)["token_ids"]
                        if eager:
                            reference = cold
                        else:
                            self.assertEqual(cold, reference)
                            self.assertTrue(engine.model_runner.graphs)
                        hot = engine.generate([prompt], params)["token_ids"]
                        self.assertEqual(hot, cold)
                        self.assertGreater(engine.prefix_cache_stats()["hit_tokens"], 0)
                        engine.clear_prefix_cache()
                        request = engine.add_prompt(
                            prompt, SamplingParams(max_tokens=30, ignore_eos=True)
                        )
                        engine.step()
                        self.assertTrue(engine.cancel_request(request))
                        engine.generate([list(range(300, 365)), prompt], params)
                        self.assertFalse(
                            any(b.ref_count for b in engine.scheduler.block_manager.blocks)
                        )
                    del engine
                    torch._dynamo.reset()
                    gc.collect()
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
