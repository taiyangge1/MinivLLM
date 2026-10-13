import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.validate_reference import compare_rows, prompt_cases
from myvllm.utils.experiment import experiment_report, model_identity, save_report
from scripts.validate_gpu import require_gpu


class ExperimentTests(unittest.TestCase):
    def test_aggregator_metadata_does_not_initialize_a_cuda_context(self):
        import subprocess

        def run(command, **kwargs):
            output = ""
            if command[0] == "nvidia-smi":
                output = "RTX test, 8192, 8.9\n" if "name,memory" in command[1] else "595\n"
            return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_initialized", return_value=False),
            patch(
                "torch.cuda.get_device_properties", side_effect=AssertionError("CUDA initialized")
            ),
            patch("subprocess.run", side_effect=run),
        ):
            report = experiment_report({})
        self.assertEqual(report["metadata"]["gpus"][0]["total_memory_bytes"], 8192 * 2**20)

    def test_local_model_identity_detects_metadata_and_weight_content_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text('{"model_type": "llama"}')
            (path / "model.safetensors").write_bytes(b"test")
            first = model_identity(path)
            (path / "config.json").write_text('{"model_type": "qwen3"}')
            second = model_identity(path)
            self.assertNotEqual(first["metadata_sha256"], second["metadata_sha256"])
            self.assertEqual(first["weight_manifest_sha256"], second["weight_manifest_sha256"])
            self.assertIsNone(first["revision"])
            (path / "model.safetensors").write_bytes(b"best")
            third = model_identity(path)
            self.assertNotEqual(first["weight_manifest_sha256"], third["weight_manifest_sha256"])

    def test_download_revision_is_taken_from_local_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            record = path / ".cache/huggingface/download/config.json.metadata"
            record.parent.mkdir(parents=True)
            record.write_text("abc123\netag\n123\n")
            self.assertEqual(model_identity(path)["revision"], "abc123")

    def test_envelope_preserves_results_and_serializes_paths(self):
        with patch("torch.cuda.is_available", return_value=False):
            report = experiment_report(
                {"summary": {"tps": 1}},
                model="org/model",
                workload={"seed": 42},
                measurement={"repeats": 7},
            )
        self.assertEqual(report["summary"], {"tps": 1})
        self.assertEqual(len(report["metadata"]["source_sha256"]), 64)
        self.assertEqual(report["metadata"]["gpus"], [])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested/report.json"
            save_report(path, report)
            self.assertEqual(json.loads(path.read_text()), report)
            with self.assertRaises(ValueError):
                save_report(path, {"bad": float("nan")})
            self.assertEqual(json.loads(path.read_text()), report)

    def test_missing_rows_fail_and_argmax_disagreement_is_diagnostic(self):
        reference = [torch.tensor([1.0, 1.001]), torch.tensor([2.0, 0.0])]
        actual = [torch.tensor([1.002, 1.001]), reference[1].clone()]
        result = compare_rows(actual, reference, atol=0.01, rtol=0)
        self.assertTrue(result["logits_aligned"])
        self.assertEqual(result["first_argmax_mismatch"], 0)
        self.assertLess(result["reference_margin_at_mismatch"], 0.002)
        self.assertFalse(compare_rows(actual[:1], reference, atol=0.01, rtol=0)["logits_aligned"])
        self.assertFalse(compare_rows([], reference, atol=0.01, rtol=0)["logits_aligned"])

    def test_extended_lengths_cover_boundaries_and_leave_context_room(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return [1, 2, 3]

        cases = prompt_cases(Tokenizer(), "extended", 2048, 8, 16)
        lengths = list(map(len, cases))
        self.assertTrue({15, 16, 17, 31, 32, 33, 63, 64, 65, 512, 1024}.issubset(lengths))
        self.assertLess(max(lengths) + 8, 2048)

    def test_gpu_entrypoint_refuses_unavailable_cuda_and_missing_models(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "cannot pass by skipping"):
                require_gpu([])
        with patch("torch.cuda.is_available", return_value=True):
            with self.assertRaises(ValueError):
                require_gpu(["/nonexistent/checkpoint"])


if __name__ == "__main__":
    unittest.main()
