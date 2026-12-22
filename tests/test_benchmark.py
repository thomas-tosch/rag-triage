import json
import math
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from benchmark.audit import audit
from benchmark.__main__ import main
from benchmark.dataset import check_report_folder, checksum, save, select, verify
from benchmark.metrics import compare, score
from benchmark.report import html, report
from benchmark.retrieval import Sparse, terms, fuse
from benchmark.runner import run
from benchmark.pilot import label, render, INSTRUCTIONS


def article(title, text, qid):
    return dict(
        title=title,
        paragraphs=[
            dict(
                context=text,
                qas=[
                    dict(
                        id=qid,
                        question=title + "?",
                        is_impossible=False,
                        answers=[dict(text=text, answer_start=0)],
                    ),
                    dict(id=qid + "-neg", question="unknown?", is_impossible=True, answers=[]),
                ],
            )
        ],
    )


class BenchmarkTests(unittest.TestCase):
    def test_pilot_contract(self):
        prompts = [render("Café", "Where?", v) for v in INSTRUCTIONS]
        self.assertEqual(len(set(prompts)), 4)
        self.assertEqual(len({s.split("Passage: ")[1] for s in prompts}), 1)
        self.assertEqual(label("ABSTAIN.", ["Paris"]), "mismatch")
        self.assertEqual(label("ABSTAIN", ["Paris"]), "abstain")
        self.assertEqual(label("PARIS", ["Paris"]), "match")

    def test_select(self):
        train = [article("blue", "blue boat", "a"), article("red", "red fox", "b")]
        dev = [article("green", "green garden", "c")]
        result = select(train, dev)
        self.assertEqual(result, select(train[::-1], dev))
        self.assertEqual([len(x) for x in result], [3, 2, 1])
        for bad in [
            article("green", "red fox", "c"),
            article("red", "new", "d"),
            article("green", "new", "a"),
        ]:
            with self.assertRaises(ValueError):
                select(train, [bad])
        dev[0]["paragraphs"][0]["qas"][0]["answers"][0]["answer_start"] = 1
        with self.assertRaisesRegex(ValueError, "invalid span"):
            select(train, dev)

    def test_index(self):
        self.assertEqual(terms("Noe\u0308l! Noël"), ["noël", "noël"])
        docs = {"b": "foo foo", "a": "foo bar", "c": "foo baz"}
        index = Sparse(docs, "bm25")
        self.assertAlmostEqual(dict(index.postings["foo"])[1], math.log(1 + 0.5 / 3.5) * 4.4 / 3.2)
        self.assertEqual(index.search("foo foo"), ["b", "a", "c"])
        self.assertEqual(index.search("unknown"), [])
        self.assertEqual(Sparse(docs, "overlap").search("foo"), ["a", "b", "c"])
        self.assertEqual(fuse([["a", "b"], ["c", "b"]]), ["b", "a", "c"])

    def test_multiple_positives(self):
        s = score(["a", "d", "b"], {"a", "b"})
        self.assertEqual((s["hit1"], s["recall1"], s["recall3"]), (1, 0.5, 1))
        self.assertAlmostEqual(s["ndcg3"], 1.5 / (1 + 1 / math.log2(3)))
        self.assertEqual(score([], {"x"})["mrr100"], 0)
        self.assertEqual(score(list(map(str, range(101))), {"100"})["mrr100"], 0)
        for ranking, gold in [(["a", "a"], {"a"}), ([], set())]:
            with self.assertRaises(ValueError):
                score(ranking, gold)

    def test_pairs(self):
        a, b = [dict(id=i, article=i, source="s", ranked=["s"]) for i in ("1", "2")]
        old, new = [a, b | dict(ranked=[])], [a | dict(ranked=[]), b]
        result = compare(old, new)
        self.assertEqual((result["regression"], result["fix"], result["delta"]), (1, 1, 0))
        self.assertEqual(result["ci95"], [-1, 1])
        self.assertIsNone(compare([a], [a])["ci95"])
        with self.assertRaises(ValueError):
            compare(old, new[::-1])

    def test_report_safety(self):
        self.assertNotIn("</script><img", html(dict(x="</script><img")))

    def test_private_reports_cannot_land_in_tracked_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "checkout"
            docs = root / "docs"
            docs.mkdir(parents=True)
            (root / "rag_triage.py").touch()
            with self.assertRaisesRegex(ValueError, "private reports"):
                check_report_folder(docs / "trial")
            with chdir(root):
                check_report_folder(Path("runs/trial"))
                check_report_folder(root.parent / "outside")
                with self.assertRaisesRegex(ValueError, "private reports"):
                    report(Path("runs/../docs"), "smoke", ["bm25"])
                with (
                    patch.object(sys, "argv", ["benchmark", "run", "docs/trial"]),
                    redirect_stderr(StringIO()) as err,
                ):
                    with self.assertRaises(SystemExit) as failure:
                        main()
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("private reports", err.getvalue())
                self.assertEqual(list(docs.iterdir()), [])

    def test_unprepared_run_can_retry_in_same_folder(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            folder = Path("runs/trial")
            with (
                patch.object(sys, "argv", ["benchmark", "run", str(folder)]),
                redirect_stderr(StringIO()) as err,
            ):
                with self.assertRaises(SystemExit) as failure:
                    main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("python -m benchmark prepare", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())
            self.assertFalse(folder.exists())

    def test_offline_smoke(self):
        train = [article("blue", "blue boat", "a"), article("red", "red fox", "b")]
        dev = [article("green", "green garden", "c")]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            pins = {}
            for name, obj in zip(
                ("corpus", "smoke", "evaluation"), select(train, dev), strict=True
            ):
                file = path / f"{name}.json"
                save(file, obj)
                pins[name] = checksum(file)
            with (
                patch("benchmark.runner.ROOT", path),
                patch.dict("benchmark.runner.PINS", pins),
                redirect_stdout(StringIO()),
            ):
                methods = ["overlap", "bm25"]
                for method in methods:
                    run(method, "smoke", path / method)
                summary = report(path, "smoke", methods)
                audit(path, "smoke", methods)
                self.assertEqual(summary["contrasts"]["bm25"]["both_hit"], 2)
                self.assertIn("blue boat", (path / "report.html").read_text(encoding="utf-8"))
                self.assertNotIn("blue boat", json.dumps(summary))
                save(path / "bm25/rankings.json", [])
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    report(path, "smoke", methods)
                with self.assertRaises(ValueError):
                    verify(file, "0" * 64)
