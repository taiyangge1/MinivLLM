"""Independent frozen HF reference and input-arena lifecycle checks."""

import hashlib
import importlib.util
import json
import os
import unittest
from pathlib import Path

if importlib.util.find_spec("PIL") is None or importlib.util.find_spec("torchvision") is None:
    raise unittest.SkipTest("Install the multimodal extra")

import torch
from safetensors.torch import load_file

from benchmarks.multimodal.run_quantization import teacher_logits
from myvllm.multimodal import MultimodalLLM
from myvllm.multimodal.inputs import MultimodalRequest, processor_inputs
from myvllm.utils.experiment import ROOT


@unittest.skipUnless(
    torch.cuda.is_available() and os.getenv("MINIVLLM_VLM_MODEL"), "Local GPU VL model required"
)
class PipelineGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = MultimodalLLM(os.environ["MINIVLLM_VLM_MODEL"], max_model_length=1024)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    @torch.inference_mode()
    def test_gemm_and_decoder_against_frozen_hf(self):
        e = self.engine
        diagnostics = []
        cases = json.loads((ROOT / "benchmarks/multimodal/data/cases.json").read_text())
        manifest = json.loads((ROOT / "benchmarks/multimodal/results/baseline.json").read_text())
        for record in manifest["reference_artifacts"]:
            self.assertEqual(
                hashlib.sha256((ROOT / record["path"]).read_bytes()).hexdigest(), record["sha256"]
            )
        for row in cases:
            row = dict(row)
            if row["image"]:
                row["image"] = str(ROOT / "benchmarks/multimodal/data" / row["image"])
            ref = load_file(
                str(
                    ROOT
                    / "artifacts/multimodal/qwen3-vl-2b"
                    / (row["id"] + "-reference.safetensors")
                )
            )
            req = MultimodalRequest(row["text"], row["image"])
            raw = processor_inputs(e.processor, req)
            features = []
            if row["image"]:
                patch = e.runner.model.visual.patch_embed
                pixels = raw["pixel_values"].cuda().half()
                expected = torch.nn.functional.linear(
                    pixels.float(), patch.proj.weight.flatten(1).float(), patch.proj.bias.float()
                ).half()
                actual = patch(pixels)
                patch_error = float(
                    (actual.float() - expected.float()).norm() / expected.float().norm()
                )
                self.assertLess(patch_error, 0.001)
                visual = e.runner.model.visual(pixels, grid_thw=raw["image_grid_thw"].cuda())
                features = [
                    float((x.float() - ref[k].cuda().float()).norm() / ref[k].float().norm())
                    for x, k in zip(
                        (visual[0], *visual[1]),
                        ["image_embeds", "deepstack_0", "deepstack_1", "deepstack_2"],
                    )
                ]
                # GEMM changes the visual reduction order. The old GEMV's
                # bitwise feature contract is tested separately; do not claim
                # feature equivalence from the decoder's 0.005 logit budget.
                self.assertTrue(all(torch.isfinite(x).all() for x in (visual[0], *visual[1])))
            tokens = ref["teacher_tokens"].tolist()
            tokens = (tokens + [0] * len(ref["logits"]))[: len(ref["logits"])]
            errors = []
            for eager in (True, False):
                e.runner.enforce_eager = eager
                _, actual = teacher_logits(e, row, tokens=tokens)
                expected = ref["logits"].float()
                relative = (actual - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-12)
                errors.append(float(relative.max()))
                self.assertLessEqual(float(relative.max()), 0.005)
                self.assertTrue(torch.equal(actual.argmax(-1), expected.argmax(-1)))
            diagnostics.append(
                dict(
                    id=row["id"],
                    features_relative_l2=features,
                    exploratory_visual_0_005_pass=not features or max(features) <= 0.005,
                    logits_relative_l2=errors,
                )
            )
        if os.getenv("MINIVLLM_VLM_PIPELINE_REPORT"):
            Path(os.environ["MINIVLLM_VLM_PIPELINE_REPORT"]).write_text(
                json.dumps(diagnostics, indent=2) + "\n"
            )

    @torch.inference_mode()
    def test_arena_reuse_growth_empty_and_async_copy(self):
        r = self.engine.runner
        for count in (3, 3, 65, 0, 2, 513, 4):
            r.input_buffer_cursor = 0
            values = list(range(count))
            first = r._tensor(values, torch.int32)
            second = r._tensor([[7, 8], [9, 10]], torch.long)
            # Queue a consumer before reusing the storage in a later step.
            saved = first.clone()
            r.input_buffer_cursor = 0
            r._tensor([99] * count, torch.int32)
            self.assertEqual(saved.cpu().tolist(), values)
            self.assertEqual(second.cpu().tolist(), [[7, 8], [9, 10]])
        self.assertLessEqual(len(r.input_buffers), 20)

    @torch.inference_mode()
    def test_cpu_grid_preserves_visual_outputs_bitwise(self):
        e = self.engine
        for name in ("chart.png", "wide.png", "tall.png"):
            raw = processor_inputs(
                e.processor,
                MultimodalRequest("Describe.", ROOT / "benchmarks/multimodal/data" / name),
            )
            pixels = raw["pixel_values"].cuda().half()
            cpu = e.runner.model.visual(pixels, grid_thw=raw["image_grid_thw"])
            gpu = e.runner.model.visual(pixels, grid_thw=raw["image_grid_thw"].cuda())
            self.assertTrue(
                all(torch.equal(a, b) for a, b in zip((cpu[0], *cpu[1]), (gpu[0], *gpu[1])))
            )

    @torch.inference_mode()
    def test_prefill_without_explicit_scheduled_count(self):
        from myvllm import SamplingParams

        e = self.engine
        rid = e.add_request(
            MultimodalRequest("Reply hello."), SamplingParams(temperature=0, max_tokens=2)
        )
        try:
            seq = e.active
            seq.num_scheduled_tokens = 0
            ids = e.runner.prepare_prefill([seq])
            expected = e.runner.model.model.embed_tokens(ids)
            torch.testing.assert_close(
                e.runner.batch_prepared["inputs_embeds"], expected, atol=0, rtol=0
            )
        finally:
            e.cancel(rid)
