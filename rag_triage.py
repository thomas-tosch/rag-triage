"""Offline RAG trace evaluation. JSON null means abstention."""

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def normalize(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def string(value):
    return isinstance(value, str) and bool(value.strip())


def strings(values):
    return isinstance(values, list) and all(map(string, values)) and len(set(values)) == len(values)


def unique_fields(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate JSON field")
    return row


def load(path, spec):
    return load_with_hash(path, spec)[0]


def load_with_hash(path, spec):
    records = {}
    digest = hashlib.sha256()
    with path.open("rb") as lines:
        for number, raw in enumerate(lines, 1):
            digest.update(raw)
            try:
                line = raw.decode("utf-8-sig" if number == 1 else "utf-8")
                row = json.loads(line, object_pairs_hook=unique_fields)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if (
                not isinstance(row, dict)
                or row.keys() != spec.keys()
                or not all(check(row[key]) for key, check in spec.items())
            ):
                raise ValueError(f"{path}:{number}: expected valid fields {list(spec)}")
            if row["id"] in records:
                raise ValueError(f"{path}:{number}: duplicate ID")
            records[row["id"]] = row
    if not records:
        raise ValueError(f"{path}: empty input")
    return records, digest.hexdigest()


GOLD = dict(id=string, lang=string, question=string, answers=strings, evidence=strings)
TRACE = dict(
    id=string,
    retrieved=strings,
    context=strings,
    answer=lambda x: x is None or string(x),
    citations=strings,
)


def classify(case, trace, k):
    """Single-hop tasks. Any one gold document is sufficient."""
    evidence = set(case["evidence"])
    context = set(trace["context"])
    citations = set(trace["citations"])
    answer = trace["answer"]
    if bool(evidence) != bool(case["answers"]):
        raise ValueError(f"{case['id']}: answers and evidence must both be empty or populated")
    ranked = trace["retrieved"][:k]
    if not context.issubset(ranked):
        raise ValueError(f"{case['id']}: context outside top {k}. Check -k and the retrieved IDs.")
    if answer is None and citations:
        raise ValueError(f"{case['id']}: abstention with citations")
    if not evidence:
        return "ok" if answer is None else "unsupported_answer"
    if evidence.isdisjoint(ranked):
        return "retrieval_miss"
    if evidence.isdisjoint(context):
        return "context_drop"
    if answer is None:
        return "false_abstention"
    if normalize(answer) not in map(normalize, case["answers"]):
        return "answer_mismatch"
    if not citations or not citations <= context & evidence:
        return "citation_error"
    return "ok"


def rate(n, d):
    return {"count": n, "total": d, "rate": round(n / d, 6) if d else None}


def evaluate(gold, traces, k):
    if not gold or k < 1 or gold.keys() != traces.keys():
        raise ValueError("positive k and identical, nonempty case IDs required")
    labels = {}
    by_language = defaultdict(list)
    for key, case in sorted(gold.items()):
        labels[key] = classify(case, traces[key], k)
        by_language[case["lang"]].append(key)

    def summary(ids):
        counts = Counter(labels[i] for i in ids)
        answerable = sum(bool(gold[i]["answers"]) for i in ids)
        hits = answerable - counts["retrieval_miss"]
        available = hits - counts["context_drop"]
        return dict(
            passed=rate(counts["ok"], len(ids)),
            hit_at_k=rate(hits, answerable),
            false_abstention=rate(counts["false_abstention"], available),
            unsupported_answer=rate(counts["unsupported_answer"], len(ids) - answerable),
            labels=dict(counts),
        )

    return dict(
        overall=summary(labels),
        cases=labels,
        by_language={lang: summary(ids) for lang, ids in sorted(by_language.items())},
    )


def compare(baseline: dict, candidate: dict) -> dict:
    before = {key for key, label in baseline["cases"].items() if label == "ok"}
    after = {key for key, label in candidate["cases"].items() if label == "ok"}
    return dict(regressions=sorted(before - after), fixes=sorted(after - before))


def print_summary(result):
    passed = result["overall"]["passed"]
    score = f"{passed['count']}/{passed['total']} passed"
    if "baseline" not in result:
        print(score)
        return
    baseline = result["baseline"]
    before = baseline["overall"]["passed"]
    print(f"{before['count']}/{before['total']} -> {score}")
    print(f"Fixes: {len(result['fixes'])}   Regressions: {len(result['regressions'])}")
    old_hits = baseline["overall"]["hit_at_k"]
    hits = result["overall"]["hit_at_k"]
    if hits["total"]:
        print(
            f"Hit@{result['k']}: {old_hits['count']}/{old_hits['total']} -> {hits['count']}/{hits['total']}"
        )
    else:
        print(f"Hit@{result['k']}: undefined (no answerable cases)")
    changes = Counter()
    for key, old in baseline["cases"].items():
        new = result["cases"][key]
        if old != "ok" and new not in ("ok", old):
            changes[old, new] += 1
    for (old, new), count in sorted(changes.items()):
        print(f"Still failing: {count}  {old} -> {new}")
    for key in result["regressions"]:
        print(f"{json.dumps(key)}  {result['cases'][key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument(
        "--summary", action="store_true", help="show pass counts and regressions instead of JSON"
    )
    args = parser.parse_args()
    try:
        gold, gold_hash = load_with_hash(args.gold, GOLD)
        candidate, candidate_hash = load_with_hash(args.candidate, TRACE)
        result = evaluate(gold, candidate, args.k)
        result["k"] = args.k
        result["sha256"] = {"gold": gold_hash, "candidate": candidate_hash}
        if args.baseline:
            traces, result["sha256"]["baseline"] = load_with_hash(args.baseline, TRACE)
            baseline = evaluate(gold, traces, args.k)
            result["baseline"] = baseline
            result.update(compare(baseline, result))
        if args.summary:
            print_summary(result)
        else:
            print(json.dumps(result, indent=2, sort_keys=True))
        return int(bool(result.get("regressions")))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
