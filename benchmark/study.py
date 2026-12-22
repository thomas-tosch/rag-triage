"""Experiment 004. Article sampling and controlled changes to delivered text."""

import time
from collections import Counter
from pathlib import Path
from rag_triage import normalize
from .dataset import INPUTS, ROOT, checksum, digest, read, save, verify
from .runner import load
from .retrieval import Sparse, fuse
from .pilot import render

NOTICE = "Weather notice for Cedar Quay. Fog is forecast near the breakwater until sunrise."


def order(value: str) -> str:
    return digest("004:" + value)


def sample() -> list[dict]:
    for name, sha in INPUTS.items():
        verify(ROOT / name, sha)
    train, dev = (read(ROOT / name)["data"] for name in INPUTS)
    smoke = load("smoke")
    excluded = {normalize(a["title"]) for a in dev} | {normalize(q["article"]) for q in smoke}
    seen = {normalize(q["question"]) for a in dev for p in a["paragraphs"] for q in p["qas"]}
    seen.update(normalize(q["question"]) for q in smoke)
    freq = Counter(digest(p["context"]) for a in train for p in a["paragraphs"])
    selected = []
    for a in sorted(train, key=lambda a: order(a["title"])):
        if normalize(a["title"]) in excluded:
            continue
        options = []
        for p in a["paragraphs"]:
            body = p["context"]
            key = digest(body)
            if freq[key] != 1 or len(body) > 1500 or "<|" in body:
                continue
            for q in p["qas"]:
                if q["is_impossible"] or normalize(q["question"]) in seen or "<|" in q["question"]:
                    continue
                spans = q["answers"]
                if not spans or not all(
                    1 <= len(s["text"].split()) <= 8
                    and s["answer_start"] >= 0
                    and body.startswith(s["text"], s["answer_start"])
                    for s in spans
                ):
                    continue
                options.append(
                    dict(
                        id=q["id"],
                        article=a["title"],
                        source=key,
                        question=q["question"],
                        answers=list(dict.fromkeys(s["text"] for s in spans)),
                        offsets=[s["answer_start"] for s in spans],
                    )
                )
        if options:
            row = min(options, key=lambda r: order(r["id"]))
            selected.append(row)
            seen.add(normalize(row["question"]))
            excluded.add(normalize(a["title"]))
        if len(selected) == 350:
            break
    if len(selected) != 350:
        raise ValueError("insufficient distinct articles")
    return selected


def freeze(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    rows = sample()
    for name, items in [("development", rows[:50]), ("confirmation", rows[50:])]:
        path = folder / f"{name}.json"
        save(path, items)
        print(name, len(items), checksum(path))


def rank(folder: Path, questions: list[dict], corpus: dict) -> list:
    from .dense import Dense

    encoder = Dense()
    encoder.index(corpus, True)
    index = Sparse(corpus, "bm25")
    results = []
    for q in questions:
        start = time.perf_counter_ns()
        sparse = index.search(q["question"])
        middle = time.perf_counter_ns()
        hybrid = fuse([sparse, encoder.search(q["question"])])
        end = time.perf_counter_ns()
        results.append(
            dict(
                id=q["id"],
                bm25=sparse,
                hybrid=hybrid,
                bm25_ns=middle - start,
                hybrid_ns=end - start,
            )
        )
    save(folder / "ranks.json", results)
    return results


def treatments(q: dict, ranks: dict | None, extra: bool):
    source = q["source"]
    if ranks is None:
        variants = ["explicit", "minimal", "structured", "conservative"] if extra else ["explicit"]
        for v in variants:
            yield v, "reference", [source]
            yield v, "empty", []
        return
    if q["id"] != ranks["id"]:
        raise ValueError("unmatched ranks")
    for method in ("bm25", "hybrid"):
        yield "explicit", method, ranks[method][:1]
    yield "explicit", "reference", [source]
    yield "explicit", "empty", []
    if extra:
        yield "explicit", "notice", ["notice"]
        yield "explicit", "mixed", [source, next(k for k in ranks["bm25"] if k != source)]


def prompt_for(q: dict, corpus: dict, variant: str, keys: list[str]) -> str:
    body = "\n\n".join(NOTICE if k == "notice" else corpus[k] for k in keys)
    if "<|" in body or "<|" in q["question"]:
        raise ValueError("reserved control sequence")
    return render(body, q["question"], variant)
