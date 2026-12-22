"""Pinned inputs, independent of the offline trace evaluator."""

import hashlib
import json
import urllib.request
from pathlib import Path
from rag_triage import normalize

ROOT = Path("data")
SQUAD = "https://rajpurkar.github.io/SQuAD-explorer/dataset/"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE = f"https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/{REVISION}/"
INPUTS = {
    "train-v2.0.json": "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
    "dev-v2.0.json": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
}
MODEL = {
    "bge/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "bge/tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}


def check_report_folder(folder: Path) -> None:
    """Keep local passage reports out of trackable paths, including through links."""
    target = folder.resolve()
    for root in (target, *target.parents):
        if (root / "rag_triage.py").is_file() or (root / ".git").exists():
            if root / "runs" not in target.parents:
                raise ValueError("private reports belong under runs/ or outside the checkout")
            break
    for name in ("report.html", "summary.json"):
        if (target / name).is_symlink():
            raise ValueError(f"refusing to write through a link: {target / name}")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path: Path, expected: str) -> None:
    if checksum(path) != expected:
        raise ValueError(f"{path}: SHA-256 mismatch, move aside and prepare again")


def fetch(files: dict[str, str]) -> None:
    for name, expected in files.items():
        path = ROOT / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = (
                SQUAD + name
                if name in INPUTS
                else BGE + ("onnx/model.onnx" if name.endswith(".onnx") else path.name)
            )
            temp = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as response:
                temp.write_bytes(response.read())
            verify(temp, expected)
            temp.replace(path)
        verify(path, expected)


def save(path: Path, obj: object, *, exclusive: bool = False) -> None:
    data = json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    with path.open("x" if exclusive else "w", encoding="utf-8", newline="\n") as output:
        output.write(data + "\n")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def order(key: str) -> str:
    return digest("triage-001:" + key)


def select(train: list, dev: list) -> tuple[dict, list, list]:
    corpus, samples = {}, []
    used_titles, used_questions, ids = set(), set(), set()
    for articles, limit in [(train, 32), (dev, None)]:
        previous = set(corpus)
        pool, texts, titles = {}, set(), set()
        for article in articles:
            title = article["title"]
            if normalize(title) in used_titles:
                raise ValueError("article leakage")
            titles.add(normalize(title))
            for paragraph in article["paragraphs"]:
                body = paragraph["context"]
                key = digest(body)
                if not body.strip() or key in previous:
                    raise ValueError("empty or shared document")
                corpus[key] = body
                for q in paragraph["qas"]:
                    text, qid = q["question"], q["id"]
                    if qid in ids or not qid or not text.strip():
                        raise ValueError("invalid or duplicate question")
                    ids.add(qid)
                    texts.add(normalize(text))
                    if bool(q["answers"]) == q["is_impossible"]:
                        raise ValueError(f"{qid}: inconsistent answerability")
                    if q["is_impossible"] or normalize(text) in used_questions:
                        continue
                    answers = []
                    for answer in q["answers"]:
                        start, span = answer["answer_start"], answer["text"]
                        if start < 0 or not span.strip() or not body.startswith(span, start):
                            raise ValueError(f"{qid}: invalid span")
                        answers.append(span)
                    pool.setdefault(key, []).append(
                        dict(
                            id=qid,
                            question=text,
                            source=key,
                            article=title,
                            answers=list(dict.fromkeys(answers)),
                        )
                    )
        chosen, seen = [], set()
        for key in sorted(pool, key=order):
            for row in sorted(pool[key], key=lambda x: order(x["id"])):
                text = normalize(row["question"])
                if text not in seen:
                    chosen.append(row)
                    seen.add(text)
                    break
            if len(chosen) == limit:
                break
        if not chosen:
            raise ValueError("empty split")
        samples.append(chosen)
        used_titles.update(titles)
        used_questions.update(texts)
    return corpus, *samples


def prepare() -> None:
    fetch(INPUTS)
    datasets = [read(ROOT / name) for name in INPUTS]
    if any(d["version"] != "v2.0" for d in datasets):
        raise ValueError("expected SQuAD 2.0")
    result = select(*(d["data"] for d in datasets))
    for name, obj in zip(("corpus", "smoke", "evaluation"), result, strict=True):
        path = ROOT / f"{name}.json"
        save(path, obj)
        print(name, len(obj), checksum(path))
