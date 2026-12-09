import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from myvllm.config import normalize_config
from myvllm.layers.awq import (
    FORMAT,
    load_quantized_model,
    reconstructed,
    scaled_input,
    search_clip,
    search_scale,
    sha256,
)
from myvllm.layers.linear import ReplicatedLinear
from myvllm.layers.rtn import model_weight_bytes
from myvllm.layers.rtn_reference import quantize_weight
from myvllm.utils.experiment import model_identity


class AwqTests(unittest.TestCase):
    def test_search_identity_candidate_and_zero_channels(self):
        torch.manual_seed(939)
        w = (torch.randn(12, 64) * 0.03).half()
        x = torch.randn(32, 64).half()
        x[:, 0] = 0
        candidate, inverse, stats = search_scale(w, x, 32, grid=5)
        self.assertLessEqual(stats["scale_mse"], stats["rtn_mse"])
        ref = torch.nn.functional.linear(x, w).float()
        actual = torch.nn.functional.linear(
            scaled_input(x, inverse), reconstructed(candidate, 32)
        ).float()
        self.assertAlmostEqual((actual - ref).square().mean().item(), stats["scale_mse"])
        clipped, info = search_clip(candidate, scaled_input(x, inverse), 32, grid=3, batch=7)
        baseline = torch.nn.functional.linear(scaled_input(x, inverse), candidate).float()
        output = torch.nn.functional.linear(
            scaled_input(x, inverse), reconstructed(clipped, 32)
        ).float()
        self.assertLessEqual((output - baseline).square().mean().item(), info["before_mse"] + 1e-9)
        with self.assertRaises(ValueError):
            search_scale(w, torch.full_like(x, float("nan")), 32)

    def test_artifact_identity_integrity_scales_and_transaction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            original = path / "original"
            original.mkdir()
            model = torch.nn.ModuleDict({"projection": ReplicatedLinear(64, 8, False).half()})
            torch.nn.init.normal_(model["projection"].weight, std=0.03)
            p, s = quantize_weight(model["projection"].weight, 32)
            tensors = {
                "projection.qweight": p,
                "projection.weight_scales": s,
                "projection.input_scales": torch.ones(64).half(),
            }
            artifact = path / "weights.safetensors"
            save_file(tensors, str(artifact))
            manifest = dict(
                format=FORMAT,
                group_size=32,
                model=model_identity(original),
                artifact_sha256=sha256(artifact),
            )
            metadata = path / "calibration.json"
            metadata.write_text(json.dumps(manifest))
            # A changed original checkpoint is rejected before modifying any module.
            (original / "config.json").write_text("{}")
            with self.assertRaises(ValueError):
                load_quantized_model(model, path, original, 32)
            self.assertIsNotNone(model["projection"].weight)
            (original / "config.json").unlink()
            tensors["projection.input_scales"][0] = 0
            save_file(tensors, str(artifact))
            manifest["artifact_sha256"] = sha256(artifact)
            metadata.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load_quantized_model(model, path, original, 32)
            self.assertIsNotNone(model["projection"].weight)
            tensors["projection.input_scales"][0] = 1
            save_file(tensors, str(artifact))
            # Hash mismatch is independently rejected.
            with self.assertRaises(ValueError):
                load_quantized_model(model, path, original, 32)
            manifest["artifact_sha256"] = sha256(artifact)
            metadata.write_text(json.dumps(manifest))
            profile = load_quantized_model(model, path, original, 32)
            self.assertIsNone(model["projection"].weight)
            self.assertEqual(model_weight_bytes(model), p.numel() + s.numel() * 2 + 128)
            self.assertEqual(profile["quantized_layers"], 1)

    def test_alias_scale_accounting_and_holdout_isolation(self):
        from myvllm.utils.experiment import ROOT

        model = torch.nn.ModuleDict(
            {
                "producer": torch.nn.Module(),
                "linear": torch.nn.Module(),
            }
        )
        inverse = torch.ones(17).half()
        model["producer"].register_buffer("output_scales", inverse, persistent=False)
        model["linear"].register_buffer("input_scales", inverse)
        self.assertEqual(model_weight_bytes(model), 34)
        data = ROOT / "benchmarks/data"
        heldout = [
            json.loads(line) for line in (data / "awq_validation.jsonl").read_text().splitlines()
        ]
        other = [
            json.loads(line)
            for name in ("calibration", "evaluation")
            for line in (data / f"{name}.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(heldout), 16)
        self.assertTrue(all(r["split"] == "train" for r in heldout))
        self.assertFalse({r["id"] for r in heldout} & {r["id"] for r in other})
        normalize = lambda r: " ".join(
            r.get("context", r.get("text", r.get("question", ""))).split()
        )
        self.assertFalse({normalize(r) for r in heldout} & {normalize(r) for r in other})
        manifest = json.loads((data / "awq_validation_manifest.json").read_text())
        self.assertEqual(manifest["sha256"], sha256(data / "awq_validation.jsonl"))

    def test_config(self):
        with self.assertRaises(ValueError):
            normalize_config({"weight_quantization": "awq"})
        good = {"weight_quantization": "awq", "awq_checkpoint": "/tmp/awq", "dtype": "float16"}
        self.assertEqual(normalize_config(good)["weight_quantization"], "awq")
        for changes in ({"dtype": "bfloat16"}, {"world_size": 2}, {"weight_bits": 8}):
            with self.assertRaises(ValueError):
                normalize_config(good | changes)


if __name__ == "__main__":
    unittest.main()
