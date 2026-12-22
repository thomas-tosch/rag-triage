"""Verify the repeated pilot and produce aggregate prompt comparisons."""

import argparse
import re
from html import escape
from pathlib import Path
from .dataset import read, verify, save
from .pilot import INSTRUCTIONS, render, label
from .runner import load
from .retrieval import Sparse


def explorer(traces: dict) -> str:
    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>RAG Triage · Context pilot</title>
    <style>body{margin:40px auto;padding:0 20px;max-width:980px;color:#182733;
    font:16px/1.55 system-ui}summary{cursor:pointer;padding:12px 0;color:#006454}
    details{border-top:1px solid #ccd5d5}pre{white-space:pre-wrap;background:#f1f5f4;
    padding:16px}article{padding:10px 24px}small{color:#516471}p{overflow-wrap:anywhere}
    </style><small>RAG TRIAGE / 003 · ENGLISH · DEVELOPMENT</small>
    <h1>Same question, different instructions</h1>
    <p>Eight training questions, three contexts, four prompts. Expand a question to compare
    completions and inspect each exact input. Labels use strict span matching and literal
    ABSTAIN. A mismatch can be a refusal or a valid paraphrase. No citations requested.</p>"""
    ]
    for i, row in enumerate(traces["conservative"]):
        if i % 3 == 0:
            parts.append(
                f"<details><summary>{escape(row['question'])}</summary><article>"
                f"<small>{escape(row['id'])}</small><p>Reference · "
                f"{escape(' / '.join(row['answers']))}</p>"
            )
        source = (
            "annotated source"
            if row["context"] == row["source"]
            else ("other passage" if row["context"] else "no evidence")
        )
        parts.append(f"<h3>{escape(row['mode'].upper())} · {source}</h3>")
        for variant, rows in traces.items():
            r = rows[i]
            parts.append(
                f"<p><b>{escape(variant.title())}</b> · {escape(r['answer'])}</p>"
                f"<details><summary>{escape(r['outcome'])} · {r['prompt_tokens']} input tokens"
                f" · {r['wall_s']:.2f} s · inspect prompt</summary>"
                f"<pre>{escape(r['prompt'])}</pre></details>"
            )
        if i % 3 == 2:
            parts.append("</article></details>")
    return (
        "".join(parts)
        + """<p>Selected questions and reordered Wikipedia passages from
    <a href="https://rajpurkar.github.io/SQuAD-explorer/">SQuAD 2.0</a>, Rajpurkar, Jia and Liang et al.,
    <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.</p></html>"""
    )


def audit(original: Path, folder: Path):
    corpus, questions = load("corpus"), load("smoke")[:8]
    baseline = read(original / "traces.json")
    original_meta = read(original / "summary.json")
    verify(original / "traces.json", original_meta["traces_sha256"])
    if len(baseline) != 24:
        raise ValueError("incomplete baseline")
    summary, traces = {}, {}
    index = Sparse(corpus, "bm25")
    expected = [
        key for q in questions for key in (index.search(q["question"])[0], q["source"], None)
    ]
    for variant in INSTRUCTIONS:
        path = folder / variant
        meta = read(path / "summary.json")
        verify(path / "traces.json", meta["traces_sha256"])
        if meta["flags"] != original_meta["flags"] + ["--verbose-prompt"] or any(
            meta[k] != original_meta[k] for k in ("exe_sha256", "model_sha256")
        ):
            raise ValueError("different runtime or settings")
        rows = read(path / "traces.json")
        traces[variant] = rows
        for i, (a, b) in enumerate(zip(baseline, rows, strict=True)):
            q = questions[i // 3]
            if (
                any(b[k] != v or a[k] != v for k, v in q.items())
                or a["context"] != b["context"]
                or b["context"] != expected[i]
                or a["mode"] != b["mode"]
                or b["mode"] != ("bm25", "gold", "empty")[i % 3]
                or b["outcome"] != label(b["answer"], q["answers"])
            ):
                raise ValueError("unmatched case")
            key = b["context"]
            if b["prompt"] != render(corpus[key] if key else "", q["question"], variant):
                raise ValueError("prompt drift")
            if variant == "conservative" and (a["answer"], a["prompt"]) != (
                b["answer"],
                b["prompt"],
            ):
                raise ValueError("baseline changed")
        for mode, stats in meta["summary"].items():
            group = [r for r in rows if r["mode"] == mode]
            stats["tolerant_abstain"] = sum(
                bool(re.fullmatch(r"ABSTAIN\.?", r["answer"], re.I)) for r in group
            )
            stats["length_limited"] = sum(not r["ended"] for r in group)
            print(variant, mode, stats)
        summary[variant] = meta
    save(folder / "comparison.json", summary)
    (folder / "report.html").write_text(explorer(traces), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    audit(args.original, args.folder)
