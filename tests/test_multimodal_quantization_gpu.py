"""VL quantization execution checks, distinct from held-out quality metrics."""

import gc
import importlib.util
import json
import os
import unittest
from contextlib import contextmanager
from pathlib import Path

if importlib.util.find_spec("PIL") is None or importlib.util.find_spec("torchvision") is None:
    raise unittest.SkipTest("Install the multimodal extra")

import torch

from benchmarks.multimodal.run_quantization import engine_options, request, rows, teacher_logits
from myvllm import SamplingParams
from myvllm.layers.kivi import LayerKiviCache
from myvllm.layers.kivi_reference import dequantize_pages
from myvllm.layers.linear import LinearBase
from myvllm.layers.rtn_reference import dequantize_weight
from myvllm.multimodal import MultimodalLLM, MultimodalRequest
from myvllm.multimodal.inputs import processor_inputs


@contextmanager
def dense_linears(model):
    originals = []
    try:
        for module in model.modules():
            if isinstance(module, LinearBase) and module.weight is None:
                weight = dequantize_weight(
                    module.qweight,
                    module.weight_scales,
                    module.qweight.shape[1] * 2,
                    module.weight_group_size,
                )
                originals.append((module, module._linear))
                inverse = (
                    None if getattr(module, "input_scale_fused", False) else module.input_scales
                )

                def linear(x, bias, w=weight, inv=inverse):
                    if inv is not None:
                        x = (x.float() * inv.float()).half()
                    return torch.nn.functional.linear(x, w, bias)

                module._linear = linear
        yield
    finally:
        for module, original in originals:
            module._linear = original


@contextmanager
def check_cache_attention(errors):
    original = LayerKiviCache.attention

    def checked(cache, q, context, scale, heads, k=None, v=None):
        out = original(cache, q, context, scale, heads, k, v)
        inverse = getattr(cache, "output_scales", None)
        if inverse is not None:
            cache.output_scales = None
            try:
                plain = original(cache, q, context, scale, heads, k, v)
            finally:
                cache.output_scales = inverse
            torch.testing.assert_close(
                out, (plain.float() * inverse.reshape(heads, -1).float()).half(), atol=0, rtol=0
            )
        owner = cache.owner
        lens = context.context_lens.tolist()
        cu = context.cu_seqlens_q.tolist() if context.is_prefill else list(range(len(lens) + 1))
        expected = []
        for batch, length in enumerate(lens):
            begin, end = cu[batch : batch + 2]
            prefix = length - (end - begin)
            keys, values = [], []
            for offset in range(0, prefix, owner.block_size):
                page = int(context.block_tables[batch, offset // owner.block_size])
                staging = int(owner.page_map[page])
                if staging >= 0:
                    pk, pv = cache.k_float[staging], cache.v_float[staging]
                else:
                    pk = dequantize_pages(
                        cache.k_packed[page : page + 1],
                        cache.k_scale[page : page + 1],
                        cache.k_lower[page : page + 1],
                        owner.bits,
                        owner.group_size,
                        key=True,
                        dtype=q.dtype,
                    )[0]
                    pv = dequantize_pages(
                        cache.v_packed[page : page + 1],
                        cache.v_scale[page : page + 1],
                        cache.v_lower[page : page + 1],
                        owner.bits,
                        owner.group_size,
                        key=False,
                        dtype=q.dtype,
                    )[0]
                keys.append(pk[: min(owner.block_size, prefix - offset)])
                values.append(pv[: min(owner.block_size, prefix - offset)])
            keys.append(k[begin:end])
            values.append(v[begin:end])
            kk = torch.cat(keys).repeat_interleave(heads // owner.heads, dim=1).float()
            vv = torch.cat(values).repeat_interleave(heads // owner.heads, dim=1).float()
            qq = q[begin:end].transpose(0, 1).float()
            logits = qq @ kk.transpose(0, 1).transpose(1, 2) * scale
            mask = torch.arange(length, device=q.device)[None, :] > (
                prefix + torch.arange(end - begin, device=q.device)[:, None]
            )
            probs = logits.masked_fill(mask[None], float("-inf")).softmax(-1)
            expected.append((probs @ vv.transpose(0, 1)).transpose(0, 1).half())
        expected = torch.cat(expected)
        if inverse is not None:
            expected = (expected.float() * inverse.reshape(heads, -1).float()).half()
        error = float(
            (out.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)
        )
        errors.append(error)
        if not torch.isfinite(out).all() or error > 0.005:
            raise AssertionError(("KIVI independent attention", error))
        return out

    LayerKiviCache.attention = checked
    try:
        yield
    finally:
        LayerKiviCache.attention = original


@unittest.skipUnless(
    torch.cuda.is_available() and os.getenv("MINIVLLM_VLM_MODEL") and os.getenv("MINIVLLM_VLM_AWQ"),
    "CUDA, local VL model and real-image AWQ checkpoint required",
)
class MultimodalQuantizationGpuTests(unittest.TestCase):
    diagnostics = {}

    def tearDown(self):
        gc.collect()
        torch.cuda.empty_cache()

    @classmethod
    def tearDownClass(cls):
        if os.getenv("MINIVLLM_VLM_TEST_REPORT"):
            Path(os.environ["MINIVLLM_VLM_TEST_REPORT"]).write_text(
                json.dumps(cls.diagnostics, indent=2) + "\n"
            )

    @torch.inference_mode()
    def test_awq_reconstructed_decoder_and_float_vision(self):
        opts = engine_options("awq") | dict(enforce_eager=True, awq_prefill_optimized=True)
        opts["awq_checkpoint"] = os.environ["MINIVLLM_VLM_AWQ"]
        data = rows()
        with MultimodalLLM(os.environ["MINIVLLM_VLM_MODEL"], **opts) as e:
            self.assertEqual(
                e.runner.weight_quantization_profile["attention_output_scale_fusion_layers"],
                len(e.runner.model.model.layers),
            )
            linears = [m for m in e.runner.model.modules() if isinstance(m, LinearBase)]
            self.assertEqual(sum(m.weight is None for m in linears), 112)
            self.assertTrue(
                all(p.dtype == torch.float16 for p in e.runner.model.visual.parameters())
            )
            actual = []
            selected = [data[0], next(r for r in data if r["task"] == "text")]
            for row in selected:
                _, logits = teacher_logits(e, row, tokens=[1, 2, 3, 4, 5, 6, 7, 8])
                actual.append(logits)
            errors = []
            with dense_linears(e.runner.model):
                for row, packed in zip(selected, actual):
                    _, expected = teacher_logits(e, row, tokens=[1, 2, 3, 4, 5, 6, 7, 8])
                    relative = (packed - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(
                        1e-12
                    )
                    errors.extend(relative.tolist())
                    self.assertLess(relative.max().item(), 0.005)
                    self.assertTrue(torch.equal(packed.argmax(-1), expected.argmax(-1)))
            self.diagnostics["awq_reconstructed_logit_max_relative_l2"] = max(errors)
            patch = e.runner.model.visual.patch_embed
            backend = patch.backend
            patch.backend = "gemv"
            features = []
            for row in [data[0], next(r for r in data if r["task"] == "ocr")]:
                inputs = processor_inputs(e.processor, request(row))
                pixels = inputs["pixel_values"].cuda().half()
                grid = inputs["image_grid_thw"].cuda()
                patch.use_optimized = False
                old = e.runner.model.visual(pixels, grid_thw=grid)
                patch.use_optimized = True
                new = e.runner.model.visual(pixels, grid_thw=grid)
                errs = [
                    float((a.float() - b.float()).norm() / b.float().norm())
                    for a, b in zip((new[0], *new[1]), (old[0], *old[1]))
                ]
                features.append(
                    dict(
                        id=row["id"],
                        relative_l2=errs,
                        bitwise_equal=[
                            torch.equal(a, b) for a, b in zip((new[0], *new[1]), (old[0], *old[1]))
                        ],
                    )
                )
                self.assertTrue(all(features[-1]["bitwise_equal"]))
            self.diagnostics["vision_patch_equivalence"] = features
            patch.backend = backend

    @torch.inference_mode()
    def test_kivi_independent_attention_and_graph_lifecycle(self):
        data = rows()
        selected = [data[0], next(r for r in data if r["task"] == "ocr")]
        for bits in (4, 2):
            opts = engine_options(f"awq_kivi{bits}")
            opts["awq_prefill_optimized"] = True
            opts["awq_checkpoint"] = os.environ["MINIVLLM_VLM_AWQ"]
            with MultimodalLLM(os.environ["MINIVLLM_VLM_MODEL"], **opts) as e:
                params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
                e.runner.enforce_eager = True
                errors = []
                with check_cache_attention(errors):
                    expected = e.generate_batch([request(r) for r in selected], params)
                e.runner.enforce_eager = False
                actual = e.generate_batch([request(r) for r in selected], params)
                self.assertEqual(
                    [r["token_ids"] for r in expected], [r["token_ids"] for r in actual]
                )
                self.assertGreater(e.runner.kivi_cache.compressed_pages, 0)
                self.assertGreater(e.runner.graph_replays, 0)
                # A canceled staged image must not leak pages into a different
                # image or a pure-text request, including one deferred neighbor.
                ids = [e.add_request(request(r), params) for r in selected]
                e.step_batch()
                self.assertTrue(e.cancel(ids[0]))
                while e.requests:
                    e.step_batch()
                e.pop_result(ids[1])
                text = e.generate(MultimodalRequest("Reply hello."), params)
                self.assertEqual(len(text["token_ids"]), 8)
                self.assertFalse(any(b.ref_count for b in e.scheduler.block_manager.blocks))
                self.diagnostics[f"kivi{bits}"] = dict(
                    attention_rows=len(errors),
                    max_relative_l2=max(errors),
                    compressed_pages=e.runner.kivi_cache.compressed_pages,
                    graph_replays=e.runner.graph_replays,
                )

    @torch.inference_mode()
    def test_kivi_tight_pool_recompute(self):
        events = []
        opts = engine_options("awq_kivi4") | dict(
            max_cached_blocks=16, max_num_sequences=3, awq_prefill_optimized=True
        )
        opts["awq_checkpoint"] = os.environ["MINIVLLM_VLM_AWQ"]
        data = rows()
        selected = [data[0], next(r for r in data if r["task"] == "ocr")]
        with MultimodalLLM(
            os.environ["MINIVLLM_VLM_MODEL"], trace_callback=events.append, **opts
        ) as e:
            results = e.generate_batch(
                [request(r) for r in selected] + [MultimodalRequest("Reply hello.")],
                SamplingParams(temperature=0, max_tokens=96, ignore_eos=True),
            )
            self.assertTrue(any(event["event"] == "preempt" for event in events))
            self.assertTrue(all(len(r["token_ids"]) == 96 for r in results))
            self.assertFalse(any(b.ref_count for b in e.scheduler.block_manager.blocks))
            self.diagnostics["tight_pool_preemptions"] = sum(
                event["event"] == "preempt" for event in events
            )


if __name__ == "__main__":
    unittest.main()
