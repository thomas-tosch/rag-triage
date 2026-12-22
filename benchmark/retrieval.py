"""Deterministic sparse scoring and rank fusion."""

import heapq
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence

Ranking = list[str]


def terms(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())


def top(scores: dict, depth: int) -> list:
    return heapq.nsmallest(depth, scores, key=lambda i: (-scores[i], i))


class Sparse:
    def __init__(self, corpus: dict[str, str], method: str):
        if method not in ("overlap", "bm25"):
            raise ValueError(method)
        self.ids = sorted(corpus)
        self.postings: defaultdict[str, list[tuple[int, float]]] = defaultdict(list)
        lengths = []
        for i, key in enumerate(self.ids):
            counts = Counter(terms(corpus[key]))
            lengths.append(counts.total())
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        if not sum(lengths):
            raise ValueError("no indexable terms")
        n, avg = len(lengths), sum(lengths) / len(lengths)
        for term, entries in self.postings.items():
            df = len(entries)
            idf = math.log1p((n - df + 0.5) / (df + 0.5))
            self.postings[term] = [
                (
                    i,
                    1
                    if method == "overlap"
                    else idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * lengths[i] / avg)),
                )
                for i, tf in entries
            ]

    def search(self, question: str, depth: int = 100) -> Ranking:
        scores: defaultdict[int, float] = defaultdict(float)
        for term in dict.fromkeys(terms(question)):
            for i, weight in self.postings.get(term, ()):
                scores[i] += weight
        return [self.ids[i] for i in top(scores, depth)]


def fuse(rankings: Sequence[Ranking], depth: int = 100) -> Ranking:
    scores: defaultdict[str, float] = defaultdict(float)
    for ranking in rankings:
        for i, key in enumerate(ranking, 1):
            scores[key] += 1 / (60 + i)
    return top(scores, depth)
