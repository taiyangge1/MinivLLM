"""Candidate persistence and independent data-selection contracts."""

import tempfile
import unittest
from pathlib import Path

import torch

from benchmarks.validate_awq_candidates import attach_inverse, load_candidate, save_candidate
from myvllm.layers.awq import scaled_input
from scripts.prepare_awq_independent import select_rows


class CandidateTests(unittest.TestCase):
    def test_dense_checkpoint_roundtrip_preserves_input_scale_and_rejects_tampering(self):
        torch.manual_seed(939)
        model = torch.nn.Sequential(torch.nn.Linear(128, 32, bias=False)).half()
        inverse = torch.linspace(0.5, 1.5, 128).half()
        attach_inverse(model[0], inverse)
        x = torch.randn(9, 128).half()
        expected = torch.nn.functional.linear(scaled_input(x, inverse), model[0].weight)
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        spec = dict(
            weight_manifest_sha256="test-weights", metadata_sha256={"config.json": "test-config"}
        )
        manifest = dict(variant="local_asym", model=spec)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            save_candidate(model, path, manifest)
            loaded = torch.nn.Sequential(torch.nn.Linear(128, 32, bias=False)).half()
            load_candidate(loaded, path, spec, "local_asym")
            torch.testing.assert_close(loaded(x), expected, rtol=0, atol=0)
            with (path / "dense.safetensors").open("ab") as stream:
                stream.write(b"corruption")
            with self.assertRaises(AssertionError):
                load_candidate(loaded, path, spec, "local_asym")

    def test_selection_excludes_ids_normalized_content_and_titles(self):
        def row(i, text, title=None):
            result = dict(id=str(i), dataset="wikitext2", text=text)
            if title is not None:
                result["title"] = title
            return result

        existing = [row(0, "original text", "A title")]
        candidates = [
            row(0, "different text"),
            row(1, "original  text"),
            row(2, "different", "a TITLE"),
            row(3, "valid one", "B"),
            row(4, "valid two", "C"),
        ]
        selected = select_rows(candidates, existing, {"wikitext2": 2})
        self.assertEqual({r["id"] for r in selected}, {"3", "4"})
        self.assertEqual(
            selected, select_rows(list(reversed(candidates)), existing, {"wikitext2": 2})
        )
        with self.assertRaises(ValueError):
            select_rows(candidates, existing, {"wikitext2": 3})


class PairedStatisticsTests(unittest.TestCase):
    def test_constant_ppl_shift_and_exact_discordance(self):
        import math

        from benchmarks.analyze_awq_candidates import paired_arc, paired_ppl

        a = [dict(id=f"wikitext:{i}", tokens=i + 3, nll=2 * (i + 3)) for i in range(8)]
        b = [dict(r, nll=r["nll"] + 0.2 * r["tokens"]) for r in a]
        stats = paired_ppl(a, b, repeats=200)
        for number in [stats["relative_ppl_change"], *stats["ci95"]]:
            self.assertAlmostEqual(number, math.expm1(0.2))
        a = [dict(id=str(i), answer="A", predictions={"raw": "B"}) for i in range(8)]
        b = [dict(r, predictions={"raw": "A"}) for r in a]
        stats = paired_arc(a, b, "raw", repeats=200)
        self.assertEqual(stats["delta_percentage_points"], 100.0)
        self.assertEqual(stats["ci95_percentage_points"], [100.0, 100.0])
        self.assertEqual(stats["mcnemar_exact_two_sided_p"], 2 / 256)
        self.assertEqual(paired_arc(a, a, "raw", repeats=200)["mcnemar_exact_two_sided_p"], 1.0)
