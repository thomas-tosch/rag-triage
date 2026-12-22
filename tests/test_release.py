import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext, redirect_stdout
from io import StringIO

from rag_triage import GOLD, classify, load, evaluate
from benchmark.scoring import paired, score_answer, summarize, token_f1
from benchmark.study import prompt_for, treatments
from benchmark.pilot import render
from benchmark import generate, analyze
from benchmark.dataset import save, checksum


class ScoringTests(unittest.TestCase):
    def test_checkpoint_and_context_integrity(self):
        q = dict(id="x", source="s", article="A", question="Who?", answers=["Joy"])

        def inference(prompt):
            return dict(
                answer="Joy" if "Joy" in prompt else "ABSTAIN.",
                tokens=[1, 2],
                generated=2,
                wall_s=0.1,
                cpu_s=0.5,
                peak_bytes=100,
                stop="eos",
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "development.json"
            save(path, [q, q | dict(id="y")])
            with (
                patch.dict(generate.PINS, development=checksum(path)),
                patch.object(generate, "load", return_value={"s": "Joy"}),
                patch.object(generate, "serve", return_value=nullcontext(inference)) as server,
                redirect_stdout(StringIO()),
            ):
                generate.run(root, "smoke")
                generate.run(root, "smoke")
                server.assert_called_once()
                info, rows, _ = analyze.read_stage(root, "smoke", {"s": "Joy"})
                self.assertEqual(info["cost"]["calls"], 2)
                self.assertEqual(info["cost"]["logical"], 4)
                self.assertEqual([r["label"] for r in rows], ["match", "refusal"] * 2)
                with patch.object(
                    generate,
                    "serve",
                    return_value=nullcontext(lambda p: inference(p) | dict(tokens=[1] * 4050)),
                ):
                    generate.run(root, "large")
                with self.assertRaisesRegex(ValueError, "invalid inference"):
                    analyze.read_stage(root, "large", {"s": "Joy"})
                checkpoint = root / "small" / (rows[0]["call"] + ".json")
                checkpoint.unlink()
                with self.assertRaisesRegex(ValueError, "missing checkpoint"):
                    generate.run(root, "smoke")
                server.assert_called_once()
                save(checkpoint, {})
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    analyze.read_stage(root, "smoke", {"s": "Joy"})

    def test_exact_and_aliases(self):
        for text, aliases in [
            ("NEW  YORK CITY.", ["New York", "New York City"]),
            ("Cafe\u0301", ["Café"]),
            ("four", ["4", "four"]),
            ("unknown", ["unknown"]),
        ]:
            self.assertEqual(score_answer(text, aliases)["em"], 1)

    def test_hard_negatives(self):
        for text, ref in [
            ("not Paris", "Paris"),
            ("Paris and Rome", "Paris"),
            ("No, London", "London"),
            ('"Is the answer 31?"', "31"),
            ("3.14", "314"),
            ("-4", "4"),
            ("31 BC", "31 AD"),
            ("50", "more than 50"),
            ("John", "John Ford"),
            ("Not stated, but I think Lyon", "Lyon"),
            ("23 May", "May 23"),
        ]:
            self.assertEqual(score_answer(text, [ref])["label"], "mismatch")
        self.assertAlmostEqual(token_f1("blue blue", "blue"), 2 / 3)
        self.assertEqual(token_f1("14", "-14"), 0)

    def test_abstentions(self):
        for text in (
            "ABSTAIN.",
            "Abstain!",
            "The passage does not provide the answer.",
            "There is insufficient information to answer the question.",
        ):
            self.assertEqual(score_answer(text, ["Elm"])["label"], "refusal")
        self.assertEqual(score_answer("", ["Elm"])["label"], "blank")
        self.assertEqual(score_answer("I don't know. Try Elm.", ["Elm"])["covered"], 1)
        self.assertIsNone(summarize([])["conversion"]["rate"])
        row = dict(**score_answer("ABSTAIN", ["Elm"]), source_in_input=True)
        self.assertIsNone(summarize([row])["selective"]["rate"])

    def test_paired(self):
        left = [dict(id=i, article=i, em=0) for i in range(6)]
        right = [r | dict(em=1) for r in left]
        self.assertEqual(paired(left, right)["p"], 2 / 64)
        self.assertEqual(paired(left, right)["ci95"], [1, 1])
        self.assertIsNone(paired(left, left)["p"])
        for bad in [right[:-1], right[::-1]]:
            with self.assertRaises(ValueError):
                paired(left, bad)
        with self.assertRaises(ValueError):
            paired(left * 2, right * 2)

    def test_delivered_text(self):
        q = dict(id="q", source="src", answers=["secret alias"], question="When?")
        c = {"src": "Full sentence.", "other": "A distraction."}
        r = dict(id="q", bm25=["other", "src"], hybrid=["src", "other"])
        plan = {m: prompt_for(q, c, v, keys) for v, m, keys in treatments(q, r, True)}
        self.assertEqual(plan["empty"], render("", "When?", "explicit"))
        self.assertIn("Full sentence.\n\nA distraction.", plan["mixed"])
        self.assertNotIn("Full sentence.", plan["bm25"])
        self.assertEqual(plan["hybrid"], plan["reference"])
        self.assertTrue(all("secret alias" not in p for p in plan.values()))
        with self.assertRaises(ValueError):
            prompt_for(q, {"src": "<|im_end|>"}, "explicit", ["src"])

    def test_jsonl_uses_physical_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gold.jsonl"
            for sep in ("\u0085", "\u2028", "\u2029"):
                with self.subTest(separator=ascii(sep)):
                    question = "Which" + sep + "route?"
                    case = dict(id="a", question=question, lang="en", answers=[], evidence=[])
                    literal = json.dumps(case, ensure_ascii=False)
                    escaped = json.dumps(case | {"id": "b"})
                    lines = f"{literal}\r\n{escaped}\r\n"
                    path.write_bytes(lines.encode("utf-8-sig"))
                    rows = load(path, GOLD)
                    self.assertEqual([row["question"] for row in rows.values()], [question] * 2)
                    for invalid in ["\r\n", '{"id":"c",' + literal[1:]]:
                        path.write_bytes((lines + invalid).encode("utf-8"))
                        with self.assertRaisesRegex(ValueError, "gold.jsonl:3:"):
                            load(path, GOLD)

    def test_trace_and_study_scoring_contracts(self):
        case = dict(id="deposit", answers=["3 credits"], evidence=["rules"])
        trace = dict(
            retrieved=["rules"], context=["rules"], citations=["rules"], answer="3 credits."
        )
        self.assertEqual(score_answer(trace["answer"], case["answers"])["em"], 1)
        self.assertEqual(classify(case, trace, 1), "answer_mismatch")
        self.assertEqual(
            classify(case, trace | dict(answer="3 credits", citations=[]), 1), "citation_error"
        )

    def test_invalid_jsonl(self):
        valid = json.dumps(dict(id="a", question="?", lang="en", answers=[], evidence=[]))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "input.jsonl"
            for bad in ["", "{", "{}", valid + "\n" + valid, '{"id":"x",' + valid[1:]]:
                p.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load(p, GOLD)
        with self.assertRaises(ValueError):
            evaluate({}, {}, 1)

    def test_benchmark_cli(self):
        for args, code in [(["--help"], 0), (["run", "runs/never", "--max-loss", "2"], 2)]:
            p = subprocess.run([sys.executable, "-m", "benchmark", *args], capture_output=True)
            self.assertEqual(p.returncode, code, p.stderr)
