"""Bundle the same viewer with public fixtures or private replay data."""

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.dataset import check_report_folder, read
from benchmark.scoring import score_answer
from rag_triage import GOLD, TRACE, compare, evaluate, load


def ferry_trace() -> dict:
    root = Path("examples")
    gold = load(root / "gold.jsonl", GOLD)
    runs = {}
    reports = {}
    for name in ("always", "dropped", "guarded"):
        traces = load(root / f"{name}.jsonl", TRACE)
        report = reports[name] = evaluate(gold, traces, k=3)
        runs[name] = dict(
            trace=traces["en-0"],
            label=report["cases"]["en-0"],
            passed=report["overall"]["passed"],
            hits=report["overall"]["hit_at_k"],
        )
    for name in ("dropped", "guarded"):
        runs[name].update(compare(reports["always"], reports[name]))
    return dict(question=gold["en-0"]["question"], **runs)


def example(number, title, question, *, reference, source, other, bm25, hybrid, note):
    def result(rank, answer):
        return dict(
            answer=answer,
            source_in_input=rank == 1,
            context=source if rank == 1 else other,
            **score_answer(answer, [reference]),
        )

    return dict(
        id=f"DEMO-{number:02}",
        title=title,
        question=question,
        answers=[reference],
        conditions=dict(bm25=result(*bm25), hybrid=result(*hybrid), reference=result(1, reference)),
        ranks=dict(bm25=bm25[0], hybrid=hybrid[0]),
        note=note,
    )


def fixtures():
    return [
        example(
            1,
            "Last train",
            "When does the last train leave Elm?",
            reference="22:15",
            source="The last train from Elm leaves at 22:15. Boarding closes five minutes earlier.",
            other="The first train from Elm departs at 06:40. Weekend tickets are available on board.",
            bm25=(1, "22:15"),
            hybrid=(3, "06:40"),
            note="06:40 is the first train. The question asks for the last.",
        ),
        example(
            2,
            "Airport platform",
            "Which platform serves the airport?",
            reference="Platform 6",
            source="Airport express services now depart from Platform 6.",
            other="There is a ticket machine near Platform 2. Airport tickets cost nine credits.",
            bm25=(7, "ABSTAIN."),
            hybrid=(1, "Platform 6"),
            note="Platform 2 has a ticket machine. Platform 6 serves the airport.",
        ),
        example(
            3,
            "Bike return",
            "Where do I return a rental bike?",
            reference="Pier B",
            source="Rental bikes must be returned to Pier B before closing.",
            other="Pier A sells helmets. Rental bikes can be reserved by phone.",
            bm25=(9, "ABSTAIN"),
            hybrid=(1, "ABSTAIN"),
            note="The hybrid passage names Pier B, but the answer is still a refusal.",
        ),
        example(
            4,
            "South entrance",
            "Is the south entrance open?",
            reference="No",
            source="No. The south entrance remains closed until the bridge inspection is complete.",
            other="The east entrance is open every day.",
            bm25=(4, "Yes"),
            hybrid=(
                1,
                "No. The south entrance remains closed until the bridge inspection is complete. Staff can direct visitors to the east entrance, which stays open during the inspection.",
            ),
            note="The second answer starts with “No” but adds details missing from the passage. The scorer requires the whole reply to match.",
        ),
        example(
            5,
            "Locker deposit",
            "What is the locker deposit?",
            reference="3 credits",
            source="The refundable locker deposit is 3 credits.",
            other="Ticket prices start at 4 credits.",
            bm25=(1, "3 credits"),
            hybrid=(1, "3 credits."),
            note="Both replies match. The scorer ignores a final period.",
        ),
        example(
            6,
            "Library stop",
            "Which stop is closest to the library?",
            reference="Market Street",
            source="Alight at Market Street for the library.",
            other="For the museum, use Harbor Street.",
            bm25=(3, "Harbor Street"),
            hybrid=(6, "ABSTAIN"),
            note="Harbor Street serves the museum. Neither passage names the library stop.",
        ),
    ]


def build(local=None):
    if local:
        check_report_folder(local)
        cases = read(local / "cases.json")
        for q in cases:
            for r in q["conditions"].values():
                r["context"] = r["prompt"].split("\n\nPassage: ", 1)[1].rsplit("\nQuestion: ", 1)[0]
    else:
        cases = fixtures()
    data = dict(
        retrieval=read(Path("benchmarks/001.json")),
        study=read(local / "summary.json" if local else Path("benchmarks/004.json")),
        local=bool(local),
        cases=cases,
    )
    if not local:
        data["ferry"] = ferry_trace()
    template = Path("scripts/viewer.html").read_text(encoding="utf-8")
    helpers = Path("scripts/comparison.js").read_text(encoding="utf-8")
    template = template.replace("/* comparison.js */", helpers)
    page = template.replace(
        "__PAYLOAD__",
        json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )
    target = local / "report.html" if local else Path("demo/index.html")
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path)
    build(parser.parse_args().local)
