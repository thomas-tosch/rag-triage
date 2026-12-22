"""Development-only local Qwen context intervention. Windows x64, CPython 3.12."""

import argparse
import os
import re
import subprocess
import time
from pathlib import Path
from statistics import median

from rag_triage import normalize
from .dataset import ROOT, checksum, save, verify
from .retrieval import Sparse
from .runner import load, peak_bytes

BASE = ROOT / "pilot"
MODEL = BASE / "model.gguf"
EXE = BASE / "llama/llama-completion.exe"
FLAGS = (
    "--offline -ngl 0 -t 8 -tb 8 -c 4096 -n 48 --temp 0 -s 17 --no-conversation "
    "--no-display-prompt --no-escape --no-context-shift --simple-io --no-warmup --perf"
).split()


INSTRUCTIONS = {
    "conservative": (
        "Use only the passage. Return the shortest exact span that answers the question. "
        "If the passage does not supply the answer, return ABSTAIN. Output nothing else."
    ),
    "minimal": "Answer the question with a short phrase from the passage.",
    "structured": "Task: span extraction. Source: the passage below. Output: copy just the answer words from the source, or ABSTAIN if no answer is present.",
    "explicit": "Can the question be answered from the passage? If yes, write the answer using only words from the passage. If no, write ABSTAIN. Do not explain.",
}


def render(body: str, question: str, variant: str = "conservative") -> str:
    return (
        f"<|im_start|>user\n{INSTRUCTIONS[variant]}\n\nPassage: {body}\nQuestion: {question}"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def label(output: str, answers: list[str]) -> str:
    if output == "ABSTAIN":
        return "abstain"
    return "match" if normalize(output) in map(normalize, answers) else "mismatch"


def generate(prompt: str, flags: list[str]):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    start = time.perf_counter()
    with subprocess.Popen(
        [EXE, "-m", MODEL, *flags, "-p", prompt],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    ) as proc:
        raw, log = proc.communicate(timeout=120)
        elapsed = time.perf_counter() - start
        if proc.returncode:
            raise RuntimeError(log.decode(errors="replace")[-1200:])
        peak = peak_bytes(int(proc._handle))
    diagnostic = log.decode(errors="replace").replace("\r", "")
    if "--verbose-prompt" in flags and prompt.replace("\r", "") not in diagnostic:
        raise ValueError("runtime prompt mismatch")
    match = re.search(r"prompt eval time\s*=\s*[\d.]+ ms /\s*(\d+) tokens", diagnostic)
    if not match or int(match[1]) + 48 > 4096 or "truncating" in diagnostic.lower():
        raise ValueError("unverified prompt length")
    raw = raw.decode()
    output = raw.strip()
    answer = output.removesuffix("[end of text]").strip()
    if not answer:
        raise ValueError("empty completion")
    return dict(
        raw=raw,
        answer=answer,
        ended=output.endswith("[end of text]"),
        prompt_tokens=int(match[1]),
        wall_s=elapsed,
        peak_bytes=peak,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--variant", choices=INSTRUCTIONS, default="conservative")
    parser.add_argument("--verify-echo", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    flags = [*FLAGS, "--verbose-prompt"] if args.verify_echo else FLAGS
    verify(MODEL, "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031")
    verify(BASE / "llama.zip", "370cb8d2d0c1735a5fb83eec6d4a6916f39566b9fbb864baee9f0d409b47189c")
    corpus, questions = load("corpus"), load("smoke")[:8]
    index = Sparse(corpus, "bm25")
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for q in questions:
        best = index.search(q["question"])[0]
        for mode, key in [("bm25", best), ("gold", q["source"]), ("empty", None)]:
            prompt = render(corpus[key] if key else "", q["question"], args.variant)
            result = generate(prompt, flags)
            outcome = label(result["answer"], q["answers"])
            rows.append(dict(**q, mode=mode, context=key, prompt=prompt, **result, outcome=outcome))
            save(folder / "traces.json", rows)
            print(q["id"], mode, outcome, flush=True)
    summary = {}
    for mode in ("bm25", "gold", "empty"):
        group = [r for r in rows if r["mode"] == mode]
        summary[mode] = dict(
            n=len(group),
            counts={
                k: sum(r["outcome"] == k for r in group) for k in ("match", "abstain", "mismatch")
            },
            median_s=median(r["wall_s"] for r in group),
            max_peak_bytes=max(r["peak_bytes"] for r in group),
        )
    save(
        folder / "summary.json",
        dict(
            summary=summary,
            flags=flags,
            exe_sha256=checksum(EXE),
            traces_sha256=checksum(folder / "traces.json"),
            model_sha256=checksum(MODEL),
        ),
    )


if __name__ == "__main__":
    main()
