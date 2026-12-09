"""Missing ignored image restoration must retain the frozen dataset identity."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

if importlib.util.find_spec("PIL") is None or importlib.util.find_spec("torchvision") is None:
    raise unittest.SkipTest("Install the multimodal extra")

from benchmarks.multimodal import prepare_real_data as data


class MultimodalDataTests(unittest.TestCase):
    def test_restore_missing_images_and_reject_changed_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "data_real"
            base.mkdir()
            content = b"frozen image content"
            sha = hashlib.sha256(content).hexdigest()
            records = [
                dict(
                    image="assets/coco.jpg",
                    image_sha256=sha,
                    source=dict(dataset=data.SOURCES["coco"], image_url="http://example.test/coco"),
                ),
                dict(
                    image="assets/ocr.jpg",
                    image_sha256=sha,
                    source=dict(
                        dataset=data.SOURCES["ocr"],
                        split="train",
                        revision="abc123",
                        row=207,
                        image_id="photo",
                    ),
                ),
            ]
            file = base / "calibration.jsonl"
            file.write_text("\n".join(json.dumps(r) for r in records))
            (base / "manifest.json").write_text(
                json.dumps(dict(files={file.name: data.digest(file)}))
            )
            response = Mock(content=content)
            pinned = [
                dict(
                    row_idx=207,
                    row=dict(
                        image_id="photo",
                        image=dict(src="https://example.test/--/abc123/--/photo?new-signature"),
                    ),
                )
            ]
            with (
                patch.object(data, "ROOT", root),
                patch.object(data, "HERE", root),
                patch.object(data, "fetch_rows", return_value=pinned) as fetch,
                patch.object(data.requests, "get", return_value=response) as get,
            ):
                data.restore_frozen_images()
                self.assertEqual(get.call_count, 2)
                fetch.assert_called_once_with(
                    data.SOURCES["ocr"], "train", "abc123", length=100, offset=200
                )
                for r in records:
                    self.assertEqual((root / r["image"]).read_bytes(), content)
                data.restore_frozen_images()
                self.assertEqual(get.call_count, 2)
                (root / records[0]["image"]).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Existing image changed"):
                    data.restore_frozen_images()

    def test_paired_comparison_aligns_ids_and_refuses_changed_data(self):
        from benchmarks.multimodal.summarize_quantization import compare

        reference = dict(
            results=[
                dict(id="a", task="vqa", official_accuracy=0.0),
                dict(id="b", task="vqa", official_accuracy=1.0),
            ],
            workload=dict(evaluation_sha256="fixed"),
        )
        candidate = dict(
            results=[
                dict(id="b", task="vqa", official_accuracy=1.0),
                dict(id="a", task="vqa", official_accuracy=0.0),
            ],
            workload=dict(evaluation_sha256="fixed"),
        )
        result = compare(reference, candidate, "vqa", repeats=100)
        self.assertEqual(result["delta_percentage_points"], 0.0)
        self.assertEqual(result["paired_bootstrap_95_ci_pp"], [0.0, 0.0])
        candidate["workload"]["evaluation_sha256"] = "changed"
        with self.assertRaises(ValueError):
            compare(reference, candidate, "vqa")


if __name__ == "__main__":
    unittest.main()
