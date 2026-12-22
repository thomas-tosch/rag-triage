import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from benchmark.analyze import clear_references, review
from benchmark.scoring import score_answer
from scripts.build_demo import build, ferry_trace, fixtures


class DemoTests(unittest.TestCase):
    def test_ferry_repair_keeps_retrieval_and_fixes_intact(self):
        demo = ferry_trace()
        before, after = demo["dropped"], demo["guarded"]
        self.assertEqual(before["regressions"], ["en-0"])
        self.assertEqual(before["label"], "context_drop")
        self.assertEqual(before["trace"]["retrieved"], after["trace"]["retrieved"])
        self.assertEqual(before["fixes"], after["fixes"])
        self.assertEqual(after["trace"], demo["always"]["trace"])
        self.assertEqual(after["regressions"], [])

    def test_examples_are_scored_by_v2(self):
        cases = fixtures()
        observed = {}
        for case in cases:
            for item in case["conditions"].values():
                expected = score_answer(item["answer"], case["answers"])
                self.assertEqual(item["label"], expected["label"])
                self.assertEqual(item["em"], expected["em"])
                observed[item["answer"]] = item["label"]
        self.assertEqual(observed["3 credits."], "match")
        self.assertEqual(observed["ABSTAIN."], "refusal")

    def test_public_demo_rejects_private_input(self):
        with self.assertRaisesRegex(ValueError, "private reports"):
            build(Path("demo"))


class ReferenceReviewTests(unittest.TestCase):
    def test_reanalysis_preserves_review_files(self):
        conditions = {
            "reference": dict(keys=["s"], answer="Elm"),
            "empty": dict(keys=[], answer="ABSTAIN"),
        }
        cases = [dict(id="q", question="Where?", conditions=conditions)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blind = root / "blind.json"
            key = root / "review-key.json"
            review(root, cases, {"s": "Elm"})
            original = blind.read_bytes(), key.read_bytes()
            self.assertTrue(all(content.endswith(b"\n") for content in original))
            review(root, cases, {"s": "Elm"})
            self.assertEqual((blind.read_bytes(), key.read_bytes()), original)

            batch = json.loads(blind.read_bytes())
            batch[0]["notes"] = "Review in progress"
            blind.write_text(json.dumps(batch), encoding="utf-8")
            edited = blind.read_bytes()
            with self.assertRaisesRegex(FileExistsError, "blind.json"):
                review(root, cases, {"s": "Elm"})
            self.assertEqual((blind.read_bytes(), key.read_bytes()), (edited, original[1]))

            blind.unlink()
            key.write_bytes(b"{}")
            with self.assertRaisesRegex(FileExistsError, "review-key.json"):
                review(root, cases, {"s": "Elm"})
            self.assertFalse(blind.exists())
            self.assertEqual(key.read_bytes(), b"{}")

    def setUp(self):
        self.rows = [{"id": str(i)} for i in range(13)]
        self.review = {
            "version": 1,
            "sample_sha256": "synthetic",
            "reviewer": "assistant",
            "assessments": {
                str(i): {"status": "clear" if i == 2 else "ambiguous", "rationale": "fixture"}
                for i in range(12)
            },
        }

    @patch.dict("benchmark.analyze.PINS", confirmation="synthetic")
    def test_selection_follows_ids(self):
        rows = list(reversed(self.rows[:12])) + self.rows[12:]
        self.assertEqual(clear_references(rows, self.review), [{"id": "2"}])
        with self.assertRaises(ValueError):
            clear_references(self.rows[1:], self.review)

    @patch.dict("benchmark.analyze.PINS", confirmation="synthetic")
    def test_unrelated_or_incomplete_reviews_are_rejected(self):
        for key, value in [("sample_sha256", "other"), ("reviewer", "human"), ("version", 2)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                clear_references(self.rows, self.review | {key: value})
        for key, value in [("status", "yes"), ("rationale", " ")]:
            review = deepcopy(self.review)
            review["assessments"]["2"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                clear_references(self.rows, review)
