"""Build a text-free summary and a local, self-contained case explorer."""

import json
from pathlib import Path
from .audit import checked
from .dataset import check_report_folder, save
from .metrics import compare
from .runner import load


def html(payload: dict) -> str:
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    safe = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return template.replace("__PAYLOAD__", safe)


def report(folder: Path, split: str, methods: list[str]):
    check_report_folder(folder)
    corpus, questions = load("corpus"), load(split)
    rows, runs, contrasts = {}, {}, {}
    docs, cases = {}, []
    for method in methods:
        runs[method], rows[method] = checked(folder, method, split, questions, corpus)
    for candidate in methods[1:]:
        base = "overlap" if candidate == "bm25" else "bm25"
        contrasts[candidate] = dict(
            base=base,
            **compare(rows[base], rows[candidate], candidate == "bm25" and split == "evaluation"),
        )
    if "hybrid" in runs and runs["hybrid"]["model"]["vectors"] != runs["dense"]["model"]["vectors"]:
        raise ValueError("unmatched dense indexes")
    for i, q in enumerate(questions):
        ranks, short = {}, {}
        docs[q["source"]] = corpus[q["source"]]
        for method in methods:
            ranking = rows[method][i]["ranked"]
            ranks[method] = ranking.index(q["source"]) + 1 if q["source"] in ranking else None
            short[method] = ranking[:10]
            docs.update({k: corpus[k] for k in ranking[:10]})
        cases.append(dict(**q, ranks=ranks, top=short))
    summary = dict(split=split, methods=methods, runs=runs, contrasts=contrasts)
    save(folder / "summary.json", summary)
    (folder / "report.html").write_text(
        html(dict(**summary, cases=cases, docs=docs)), encoding="utf-8"
    )
    print(folder / "report.html", json.dumps(contrasts))
    return summary
