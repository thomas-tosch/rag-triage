"""Check stored results, then rescore a prefix without the inverted index."""

import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import mean

from .dataset import read, verify
from .runner import load, PINS
from .metrics import summarize


def checked(folder: Path, method: str, split: str, queries: list, corpus: dict):
    base = folder / method
    manifest = read(base / "manifest.json")
    if (
        manifest["inputs"] != PINS
        or manifest["method"] != method
        or manifest["split"] != split
        or manifest["n"] != len(queries)
        or manifest["documents"] != len(corpus)
    ):
        raise ValueError(f"{base}: input or configuration mismatch")
    verify(base / "rankings.json", manifest["rankings_sha256"])
    rows = read(base / "rankings.json")
    for row, q in zip(rows, queries, strict=True):
        if (
            any(row[k] != q[k] for k in ("id", "source", "article"))
            or len(row["ranked"]) > 100
            or any(k not in corpus for k in row["ranked"])
        ):
            raise ValueError(f"{base}: invalid ranking for {q['id']}")
    if summarize(rows) != manifest["metrics"]:
        raise ValueError(f"{base}: metrics mismatch")
    times = sorted(read(base / "latency_ns.json"))
    if (
        len(times) != len(rows)
        or min(times) <= 0
        or any(
            times[math.ceil(p * len(times) / 100) - 1] / 1e6 != manifest[f"p{p}_ms"]
            for p in (50, 95)
        )
        or not math.isclose(1e9 / mean(times), manifest["qps"])
    ):
        raise ValueError(f"{base}: timing mismatch")
    return manifest, rows


def audit(folder: Path, split: str, methods: list[str]):
    corpus, qs = load("corpus"), load(split)
    results = {}
    for method in methods:
        manifest, rows = checked(folder, method, split, qs, corpus)
        results[method] = rows
        ranks = [
            next((n for n, doc in enumerate(r["ranked"], 1) if doc == q["source"]), 101)
            for r, q in zip(rows, qs, strict=True)
        ]
        for k in (1, 3, 5, 10):
            hits = sum(r <= k for r in ranks)
            if hits / len(qs) != manifest["metrics"][f"hit{k}"]:
                raise ValueError("hit count mismatch")
            print(method, k, hits)
    if {"dense", "hybrid", "bm25"} <= results.keys():
        for i in range(len(qs)):
            ranks = [
                {k: 1 / (j + 61) for j, k in enumerate(results[m][i]["ranked"])}
                for m in ("bm25", "dense")
            ]
            a, b = ranks
            expected = sorted(a.keys() | b.keys(), key=lambda k: (-(a.get(k, 0) + b.get(k, 0)), k))
            if expected[:100] != results["hybrid"][i]["ranked"]:
                raise ValueError(f"fusion mismatch {i}")
        print("All hybrid rankings match offline fusion")

    def tokens(s):
        return re.findall(r"\w+", unicodedata.normalize("NFC", s).casefold())

    counts = {key: Counter(tokens(body)) for key, body in corpus.items()}
    avg = mean(c.total() for c in counts.values())
    df = Counter(term for c in counts.values() for term in c)
    for i, q in enumerate(qs[:32]):
        query = list(dict.fromkeys(tokens(q["question"])))
        overlap, weighted = {}, {}
        for key, c in counts.items():
            shared = [t for t in query if t in c]
            if shared:
                overlap[key] = len(shared)
                norm = 0.3 + 0.9 * c.total() / avg
                weighted[key] = sum(
                    math.log((len(corpus) + 1) / (df[t] + 0.5)) * c[t] / (norm + c[t])
                    for t in shared
                )
        for name, scores in [("overlap", overlap), ("bm25", weighted)]:
            if name in results:
                # Algebraically equivalent scores can round differently on near ties.
                actual = results[name][i]["ranked"]
                expected = sorted(scores, key=lambda k: (-scores[k], k))[:100]
                if not all(
                    math.isclose(scores[a], scores[b], rel_tol=1e-12)
                    for a, b in zip(actual, expected, strict=True)
                ):
                    raise ValueError(f"{name} rescore mismatch {i}")
    print("Independent document scan passed for first 32 queries")
