import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from rag_triage import classify, evaluate, main, normalize, print_summary

CASE = dict(id="x", lang="fr", question="Qui ?", evidence=["a"], answers=["Zoé"])
TRACE = dict(id="x", retrieved=["b", "a"], context=["a"], citations=["a"], answer="Zoé")


class EvaluationTests(unittest.TestCase):
    def test_citation_must_be_delivered_and_approved(self):
        undelivered = CASE | dict(evidence=["a", "b"])
        extra_context = TRACE | dict(context=["a", "b"])
        for case, trace in [(undelivered, TRACE), (CASE, extra_context)]:
            with self.subTest(case=case, trace=trace):
                self.assertEqual(classify(case, trace | dict(citations=["b"]), 2), "citation_error")
                self.assertEqual(classify(case, trace, 2), "ok")

    def test_hash_identifies_the_bytes_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            gold, candidate, baseline = [
                Path(tmp) / name for name in ("gold", "candidate", "baseline")
            ]
            hashes = {}
            for path, row in [(gold, CASE), (candidate, TRACE), (baseline, TRACE)]:
                data = (json.dumps(row, ensure_ascii=False) + "\r\n").encode("utf-8-sig")
                path.write_bytes(data)
                hashes[path.name] = hashlib.sha256(data).hexdigest()

            def replace_after_scoring(cases, traces, k):
                result = evaluate(cases, traces, k)
                candidate.write_text("changed", encoding="utf-8")
                return result

            args = ["rag_triage.py", str(gold), str(candidate), "--baseline", str(baseline)]
            with (
                patch.object(sys, "argv", args),
                patch("rag_triage.evaluate", replace_after_scoring),
                redirect_stdout(StringIO()) as output,
            ):
                self.assertEqual(main(), 0)
            report = json.loads(output.getvalue())
            self.assertEqual(report["cases"]["x"], "ok")
            self.assertEqual(report["sha256"], hashes)

    def test_summary_exposes_lost_hits_on_already_failing_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            gold, candidate, baseline = [
                Path(tmp) / name for name in ("gold", "candidate", "baseline")
            ]
            before = TRACE | dict(answer="Noah")
            after = before | dict(retrieved=["b"], context=["b"], citations=["b"])
            for path, row in [(gold, CASE), (candidate, after), (baseline, before)]:
                path.write_text(json.dumps(row), encoding="utf-8")
            args = [
                "rag_triage.py",
                str(gold),
                str(candidate),
                "--baseline",
                str(baseline),
                "--summary",
            ]
            with patch.object(sys, "argv", args), redirect_stdout(StringIO()) as output:
                self.assertEqual(main(), 0)
            self.assertIn("Hit@3: 1/1 -> 0/1", output.getvalue())
            self.assertIn("Still failing: 1  answer_mismatch -> retrieval_miss", output.getvalue())

    def test_summary_without_answerable_cases(self):
        negative = CASE | dict(answers=[], evidence=[])
        result = evaluate({"x": negative}, {"x": TRACE}, 3)
        with redirect_stdout(StringIO()) as output:
            print_summary(dict(result, k=3, baseline=result, fixes=[], regressions=[]))
        self.assertIn("Hit@3: undefined (no answerable cases)", output.getvalue())

    def test_normalization(self):
        self.assertEqual(normalize("  ZOE\u0301 "), "zoé")

    def test_labels(self):
        for label, changes in [
            ("ok", {}),
            ("retrieval_miss", dict(retrieved=["b"], context=["b"])),
            ("context_drop", dict(context=[])),
            ("false_abstention", dict(answer=None, citations=[])),
            ("answer_mismatch", dict(answer="Noah")),
            ("citation_error", dict(citations=["a", "b"])),
            ("citation_error", dict(citations=[])),
        ]:
            with self.subTest(label=label, changes=changes):
                self.assertEqual(classify(CASE, TRACE | changes, 2), label)

    def test_negative(self):
        case = CASE | dict(answers=[], evidence=[])
        self.assertEqual(classify(case, TRACE, 2), "unsupported_answer")
        self.assertEqual(classify(case, TRACE | dict(answer=None, citations=[]), 2), "ok")

    def test_denominators(self):
        results = evaluate({"x": CASE}, {"x": TRACE | dict(context=[])}, 2)
        self.assertIsNone(results["overall"]["false_abstention"]["rate"])
        self.assertEqual(results["by_language"]["fr"]["hit_at_k"]["rate"], 1)

    def test_languages_with_different_denominators(self):
        gold = {"x": CASE, "y": CASE | dict(id="y", lang="en", answers=[], evidence=[])}
        traces = {"x": TRACE, "y": TRACE | dict(id="y")}
        result = evaluate(gold, traces, 2)
        en, fr = result["by_language"]["en"], result["by_language"]["fr"]
        self.assertIsNone(en["hit_at_k"]["rate"])
        self.assertIsNone(fr["unsupported_answer"]["rate"])
        self.assertEqual(result["overall"]["unsupported_answer"]["rate"], 1)
        self.assertEqual(result["overall"]["passed"]["rate"], 0.5)

    def test_invalid_inputs(self):
        for k, traces in [
            (1, {"x": TRACE}),
            (0, {"x": TRACE}),
            (2, {}),
            (2, {"x": TRACE | dict(answer=None)}),
        ]:
            with self.assertRaises(ValueError):
                evaluate({"x": CASE}, traces, k)

    def test_more_passes_can_still_fail_ci(self):
        args = [
            sys.executable,
            "rag_triage.py",
            "examples/gold.jsonl",
            "examples/dropped.jsonl",
            "--baseline",
            "examples/always.jsonl",
        ]
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(args, cwd=root, capture_output=True)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["baseline"]["overall"]["passed"]["count"], 8)
        self.assertEqual(report["overall"]["passed"]["count"], 11)
        self.assertEqual(report["fixes"], ["de-2", "en-2", "es-2", "fr-2"])
        self.assertEqual(report["regressions"], ["en-0"])
        self.assertEqual(report["cases"]["en-0"], "context_drop")
        summary = subprocess.run(args + ["--summary"], cwd=root, capture_output=True, text=True)
        self.assertEqual(summary.returncode, 1, summary.stderr)
        self.assertEqual(
            summary.stdout.splitlines(),
            [
                "8/12 -> 11/12 passed",
                "Fixes: 4   Regressions: 1",
                "Hit@3: 8/8 -> 8/8",
                '"en-0"  context_drop',
            ],
        )

    def test_cli(self):
        for new, old, code in [
            ("guarded", "always", 0),
            ("always", "guarded", 1),
            ("gold", "always", 2),
        ]:
            proc = subprocess.run(
                [
                    sys.executable,
                    "rag_triage.py",
                    "examples/gold.jsonl",
                    f"examples/{new}.jsonl",
                    "--baseline",
                    f"examples/{old}.jsonl",
                ],
                capture_output=True,
                cwd=Path(__file__).resolve().parents[1],
            )
            self.assertEqual(proc.returncode, code, proc.stderr)
            if code != 2:
                report = json.loads(proc.stdout)
                self.assertEqual(len(report["by_language"]), 4)
                self.assertEqual(len(report["regressions" if code else "fixes"]), 4)
