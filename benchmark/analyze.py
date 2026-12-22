"""Audit experiment 004 and derive text-free results and local review files."""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from .dataset import checksum, digest, read, save, verify
from .generate import PINS, load_questions, model_config, tasks
from .metrics import KS
from .runner import load
from .scoring import VERSION, paired, ratio, score_answer, summarize


def read_stage(root: Path, stage: str, corpus: dict) -> tuple[dict, list, dict]:
    size = "large" if stage == "large" else "small"
    folder = root / size
    lock_path = root / f"{stage}-lock.json"
    lock = read(lock_path)
    plan = root / f"{stage}-plan.json"
    verify(plan, lock["plan"])
    ranks = None
    if stage == "confirmation":
        verify(root / "ranks.json", lock["ranks"])
        ranks = read(root / "ranks.json")
    data = load_questions(root, stage)
    questions = {q["id"]: q for q in data}
    groups = defaultdict(list)
    calls = {}
    rows = []
    config = model_config(size)
    planned = tasks(stage, data, corpus, ranks, config)
    for item, expected in zip(read(plan), planned, strict=True):
        if item != expected:
            raise ValueError("input drift")
        key = item["call"]
        if key not in calls:
            path = folder / f"{key}.json"
            verify(path, lock["calls"][key])
            calls[key] = read(path)
        result = calls[key]
        q = questions[item["id"]]
        if (
            result["prompt"] != item["prompt"]
            or result["config"] != config
            or not result["tokens"]
            or len(result["tokens"]) + 48 > 4096
            or result["wall_s"] <= 0
            or not 0 <= result["generated"] <= 48
        ):
            raise ValueError("invalid inference record")
        row = dict(
            **item,
            article=q["article"],
            source_in_input=q["source"] in item["keys"],
            answer=result["answer"],
            **score_answer(result["answer"], q["answers"]),
        )
        rows.append(row)
        groups[item["variant"] + "/" + item["mode"]].append(row)
    if calls.keys() != lock["calls"].keys():
        raise ValueError("extra checkpoints")
    times = sorted(r["wall_s"] for r in calls.values())
    seconds = sum(times)
    cost = dict(
        calls=len(calls),
        logical=len(rows),
        seconds=seconds,
        median_s=median(times),
        p95_s=times[math.ceil(0.95 * len(times)) - 1],
        peak_bytes=max(r["peak_bytes"] for r in calls.values()),
        tokens_per_s=sum(r["generated"] for r in calls.values()) / seconds,
        length_limited=sum(r["stop"] == "limit" for r in calls.values()),
        max_input_tokens=max(len(r["tokens"]) for r in calls.values()),
        max_server_cpu_s=max(r["cpu_s"] for r in calls.values()),
    )
    metrics = {name: summarize(group) for name, group in groups.items()}
    for name in ("reference", "empty"):
        metrics["explicit12/" + name] = summarize(groups["explicit/" + name][:12])
    return (
        dict(cost=cost, groups=metrics, outputs_sha256=checksum(lock_path)),
        rows,
        groups,
    )


def review(root: Path, cases: list[dict], corpus: dict):
    # Keep condition names and case IDs out of the blind review.
    batch = []
    keys = {}
    for case in cases[:12]:
        for condition in ("reference", "empty"):
            r = case["conditions"][condition]
            key = digest("review004" + case["id"] + condition)[:14]
            keys[key] = [case["id"], condition]
            batch.append(
                dict(
                    key=key,
                    question=case["question"],
                    context=[corpus[k] for k in r["keys"]],
                    response=r["answer"],
                    sufficiency=None,
                    correctness=None,
                    refusal=None,
                    unsupported=None,
                    ambiguity=None,
                    defect=None,
                    notes=None,
                )
            )
    batch.sort(key=lambda row: row["key"])
    files = [(root / "blind.json", batch), (root / "review-key.json", keys)]
    for path, expected in files:
        if path.exists() and read(path) != expected:
            raise FileExistsError(f"review file changed, preserve it before reanalysis: {path}")
    for path, expected in files:
        if not path.exists():
            save(path, expected, exclusive=True)


def clear_references(reference: list[dict], review: dict) -> list[dict]:
    """Apply the historical assistant assessment only to its original study sample."""
    if (
        review["version"] != 1
        or review["reviewer"] != "assistant"
        or review["sample_sha256"] != PINS["confirmation"]
    ):
        raise ValueError("review provenance does not match study 004")
    assessments = review["assessments"]
    if len(assessments) != 12 or set(assessments) != {row["id"] for row in reference[:12]}:
        raise ValueError("review must cover exactly the first twelve confirmation cases")
    selected = []
    for row in reference[:12]:
        item = assessments[row["id"]]
        if item["status"] not in {"clear", "defect", "ambiguous"} or not item["rationale"].strip():
            raise ValueError("invalid study 004 assessment")
        if item["status"] == "clear":
            selected.append(row)
    return selected


def analyze(root: Path):
    summary = dict(version=VERSION, samples=PINS)
    corpus = load("corpus")
    for stage in ("development", "large"):
        summary[stage], rows, _ = read_stage(root, stage, corpus)
        save(root / f"{stage}-scores.json", rows)

    summary["confirmation"], rows, groups = read_stage(root, "confirmation", corpus)
    save(root / "confirmation-scores.json", rows)
    before, after = groups["explicit/bm25"], groups["explicit/hybrid"]
    summary["primary"] = paired(before, after)
    reference = groups["explicit/reference"]
    summary["mixed_control"] = summarize(reference[:50])
    assessments = read(Path(__file__).with_name("004-review.json"))
    summary["assistant_clear"] = summarize(clear_references(reference, assessments))
    summary["rank"] = {}
    ranks = read(root / "ranks.json")
    cases = read(root / "confirmation.json")
    by_id = {q["id"]: q for q in cases}
    for q, r in zip(cases, ranks, strict=True):
        q.update(conditions={}, ranks={})
        for method in ("bm25", "hybrid"):
            docs = r[method]
            if len(docs) != 100 or len(set(docs)) != 100 or any(k not in corpus for k in docs):
                raise ValueError("invalid top 100")
            q["ranks"][method] = docs.index(q["source"]) + 1 if q["source"] in docs else None
    for row in rows:
        by_id[row["id"]]["conditions"][row["mode"]] = row
    for method in ("bm25", "hybrid"):
        latency = sorted(r[method + "_ns"] / 1e6 for r in ranks)
        summary["rank"][method] = dict(
            p50_ms=median(latency),
            p95_ms=latency[math.ceil(0.95 * len(latency)) - 1],
            hits={
                str(k): ratio(sum((q["ranks"][method] or 101) <= k for q in cases), len(cases))
                for k in KS
            },
        )
    transitions = {}
    for name, old, new in [("source", "bm25", "hybrid"), ("mixed", "reference", "mixed")]:
        table = defaultdict(lambda: [0, 0, 0, 0])
        for q in cases:
            if new not in q["conditions"]:
                continue
            a, b = (q["conditions"][k] for k in (old, new))
            status = f"{a['source_in_input']:d}{b['source_in_input']:d}"
            table[status][2 * a["em"] + b["em"]] += 1
        transitions[name] = dict(table)
    summary["transitions"] = transitions
    review(root, cases, corpus)
    save(root / "cases.json", cases)
    save(root / "summary.json", summary)
    print(summary["primary"], transitions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
