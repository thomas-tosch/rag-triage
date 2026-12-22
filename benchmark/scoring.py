"""Version 2 deterministic short-answer scoring. No model or dataset dependency."""

import math
import random
import re
from collections import Counter
from statistics import fmean

from rag_triage import normalize

VERSION = "2.0"
REFUSAL = re.compile(
    r"(?:abstain|unknown|not (?:stated|specified|provided|mentioned|given|available)"
    r"(?: in the (?:passage|context|text))?|i (?:don't|do not) know"
    r"|(?:the )?(?:passage|text|context) (?:does not|doesn't) (?:say|specify|mention|"
    r"provide (?:this information|the answer|enough information))"
    r"|(?:the )?answer (?:is not|isn't) (?:given|provided|stated) in the (?:text|passage|context)"
    r"|(?:there is )?(?:insufficient|not enough) information(?: to answer(?: the question)?)?)"
)


def canonical(text: str) -> str:
    """Strip a single terminal sentence mark, preserving decimals, signs and internal punctuation."""
    return re.sub(r"(?<=\w)[.!?。！？]$", "", normalize(text))


def tokens(text: str) -> list[str]:
    return re.findall(r"[+-]?\d+(?:[.,:/-]\d+)*%?|[^\W\d_]+(?:['’][^\W\d_]+)*|[^\w\s]", text)


def token_f1(a: str, b: str) -> float:
    x, y = Counter(tokens(a)), Counter(tokens(b))
    denominator = x.total() + y.total()
    return 2 * (x & y).total() / denominator if denominator else 0.0


def score_answer(text: str, aliases: list[str]) -> dict:
    if (
        not isinstance(text, str)
        or not aliases
        or any(not isinstance(a, str) or not a.strip() for a in aliases)
    ):
        raise ValueError("text and nonempty references required")
    value = canonical(text)
    expected = [canonical(a) for a in aliases]
    if value in expected:
        label = "match"
    elif REFUSAL.fullmatch(value):
        label = "refusal"
    elif value:
        label = "mismatch"
    else:
        label = "blank"
    return dict(
        label=label,
        em=int(label == "match"),
        f1=0.0 if label == "refusal" else max(token_f1(value, a) for a in expected),
        covered=int(label in ("match", "mismatch")),
    )


def ratio(num: float, den: int) -> dict:
    return {"sum": num, "n": den, "rate": num / den if den else None}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    hits = [r for r in rows if r["source_in_input"]]
    em = sum(r["em"] for r in rows)
    covered = sum(r["covered"] for r in rows)
    return dict(
        exact=ratio(em, n),
        f1=ratio(sum(r["f1"] for r in rows), n),
        coverage=ratio(covered, n),
        selective=ratio(em, covered),
        refusal=ratio(sum(r["label"] == "refusal" for r in rows), n),
        blank=ratio(sum(r["label"] == "blank" for r in rows), n),
        source=ratio(len(hits), n),
        conversion=ratio(sum(r["em"] for r in hits), len(hits)),
        source_refusal=ratio(sum(r["label"] == "refusal" for r in hits), len(hits)),
    )


def paired(before: list[dict], after: list[dict]) -> dict:
    """One case per article. Exact two-sided conditional test on discordant pairs."""
    if len({r["article"] for r in before}) != len(before) or not before:
        raise ValueError("expected one pair per distinct article")
    deltas = []
    for a, b in zip(before, after, strict=True):
        if (a["article"], a["id"]) != (b["article"], b["id"]):
            raise ValueError("mismatched articles or questions")
        deltas.append(b["em"] - a["em"])
    up, down = deltas.count(1), deltas.count(-1)
    n = up + down
    rng = random.Random(17)
    draws = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(10000))
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(up, down) + 1)) / 2**n)
    return dict(
        gains=up,
        losses=down,
        n=len(before),
        delta=fmean(deltas),
        p=p if n else None,
        ci95=[draws[249], draws[9749]] if len(deltas) > 1 else None,
    )
