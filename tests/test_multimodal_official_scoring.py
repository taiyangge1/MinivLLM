"""Known official soft-credit, normalization and all-identical GT semantics."""

import unittest

from benchmarks.multimodal.official_scoring import official_score, scorer_identity


class OfficialScoringTests(unittest.TestCase):
    def test_leave_one_annotator_out_soft_credit(self):
        for task in ("vqa", "ocr"):
            for count, expected in [(0, 0.0), (1, 0.3), (2, 0.6), (3, 0.9), (4, 1.0), (10, 1.0)]:
                refs = ["yes"] * count + ["no"] * (10 - count)
                with self.subTest(task=task, count=count):
                    self.assertAlmostEqual(official_score(task, "yes", refs), expected)

    def test_numbers_articles_contractions_commas_and_decimals(self):
        for task in ("vqa", "ocr"):
            # Include heterogeneous GT so VQA's upstream normalization runs.
            for pred, answer in [
                ("the two", "2"),
                ("cant", "can't"),
                ("1,000", "1000"),
                ("3.14", "3.14"),
            ]:
                refs = [answer] * 9 + ["other"]
                with self.subTest(task=task, pred=pred):
                    self.assertEqual(official_score(task, pred, refs), 1.0)
            self.assertEqual(official_score(task, "crossing the street", ["crossing"] * 10), 0.0)

    def test_dataset_specific_processing_is_preserved(self):
        self.assertEqual(official_score("vqa", "the two", ["2"] * 10), 0.0)
        self.assertEqual(official_score("ocr", "the two", ["2"] * 10), 1.0)
        self.assertEqual(official_score("vqa", "bus.", ["bus"] * 10), 0.0)
        self.assertEqual(official_score("ocr", "bus.", ["bus"] * 10), 1.0)

    def test_require_all_ten_answers_and_pinned_sources(self):
        with self.assertRaises(ValueError):
            official_score("vqa", "yes", ["yes"] * 4)
        sources = scorer_identity()
        self.assertEqual(set(sources), {"vqa", "textvqa"})
        self.assertTrue(
            all(len(v["revision"]) == 40 and len(v["sha256"]) == 64 for v in sources.values())
        )


if __name__ == "__main__":
    unittest.main()
