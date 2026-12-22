"""Binary qrels. Only score queries with known positive evidence."""

import math
import random
from collections import defaultdict
from statistics import fmean

KS = (1, 3, 5, 10)


def score(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    if not relevant or len(set(ranked)) != len(ranked):
        raise ValueError("positive qrels and unique rankings required")
    ranks = [i for i, key in enumerate(ranked[:100], 1) if key in relevant]
    out = {"mrr100": 1 / ranks[0] if ranks else 0.0}
    for k in KS:
        found = [i for i in ranks if i <= k]
        out[f"hit{k}"] = float(bool(found))
        out[f"recall{k}"] = len(found) / len(relevant)
        out[f"ndcg{k}"] = sum(1 / math.log2(i + 1) for i in found) / sum(
            1 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1)
        )
    return out


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("empty evaluation")
    metrics = [score(row["ranked"], {row["source"]}) for row in rows]
    return {k: fmean(m[k] for m in metrics) for k in metrics[0]}


def compare(old: list[dict], new: list[dict], primary: bool = False) -> dict:
    clusters = defaultdict(list)
    outcomes = dict(fix=0, regression=0, both_hit=0, both_miss=0)
    if not old or len({a["id"] for a in old}) != len(old):
        raise ValueError("empty or duplicate queries")
    labels = {
        (False, False): "both_miss",
        (False, True): "fix",
        (True, False): "regression",
        (True, True): "both_hit",
    }
    for a, b in zip(old, new, strict=True):
        if any(a[k] != b[k] for k in ("id", "source", "article")):
            raise ValueError("unmatched queries")
        before = a["source"] in a["ranked"][:5]
        after = b["source"] in b["ranked"][:5]
        outcomes[labels[before, after]] += 1
        clusters[a["article"]].append(int(after) - int(before))
    pairs = [(sum(v), len(v)) for v in clusters.values()]
    n = len(pairs)
    observed = sum(x for x, _ in pairs)
    result: dict = dict(**outcomes, delta=observed / len(old), groups=n, ci95=None, p=None)
    if n < 2:
        return result
    rng = random.Random(17)
    draws = []
    for _ in range(10000):
        sums, counts = zip(*rng.choices(pairs, k=n))
        draws.append(sum(sums) / sum(counts))
    draws.sort()
    result["ci95"] = [draws[249], draws[9749]]
    if primary:
        rng.seed(17)
        extreme = sum(
            abs(sum(x if rng.getrandbits(1) else -x for x, _ in pairs)) >= abs(observed)
            for _ in range(100000)
        )
        result["p"] = (extreme + 1) / 100001
    return result
