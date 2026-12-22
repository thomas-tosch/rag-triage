"""One process per method. Write-once, verified runs."""

import json
import math
import os
import pickle
import platform
import sys
import time
from pathlib import Path
from statistics import fmean

from .dataset import ROOT, checksum, read, save, verify
from .metrics import summarize
from .retrieval import Sparse, fuse

PINS = {
    "corpus": "ab3cd5fbbd183fdf27380392900a7ebd64a47662816f6cdd5e54baaae10ce0b0",
    "smoke": "7f511a91fcbe5080916bdcac4d542f34120dd531c9549253ee40c46405b9e673",
    "evaluation": "14a0a0940e5d79e21ef785d8cc31d6cbe020c4cfb7e64eabe442e5fd7c4b3cdb",
}


def load(name: str):
    path = ROOT / f"{name}.json"
    verify(path, PINS[name])
    return read(path)


def peak_bytes(handle: int | None = None) -> int:
    if sys.platform == "win32":
        import ctypes as c

        class Memory(c.Structure):
            _fields_ = [
                ("cb", c.c_uint32),
                ("faults", c.c_uint32),
                ("peak", c.c_size_t),
                ("rest", c.c_size_t * 7),
            ]

        info = Memory()
        process = c.c_void_p(-1 if handle is None else handle)
        if not c.windll.psapi.GetProcessMemoryInfo(process, c.byref(info), c.sizeof(info)):
            raise c.WinError()
        return info.peak
    if handle is not None:
        raise ValueError("child process measurement requires Windows")
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def run(method: str, split: str, folder: Path) -> None:
    corpus, questions, smoke = load("corpus"), load(split), load("smoke")
    folder.mkdir(parents=True, exist_ok=False)
    encoder = None
    if method in ("dense", "hybrid"):
        from .dense import Dense

        encoder = Dense()

    seconds = 0.0
    size = 0
    if method != "dense":
        start = time.perf_counter()
        sparse = Sparse(corpus, "bm25" if method == "hybrid" else method)
        seconds = time.perf_counter() - start
        size = len(pickle.dumps(sparse, protocol=5))
    if encoder is not None:
        seconds += encoder.index(corpus, reuse=method == "hybrid")
        size += encoder.size

    if method == "hybrid":

        def search(question):
            return fuse([sparse.search(question), encoder.search(question)])
    elif method == "dense":
        search = encoder.search
    else:
        search = sparse.search

    for q in smoke[:3]:
        search(q["question"])
    rows, timings = [], []
    for q in questions:
        start = time.perf_counter_ns()
        ranked = search(q["question"])
        timings.append(time.perf_counter_ns() - start)
        if len(ranked) > 100 or any(k not in corpus for k in ranked):
            raise ValueError("invalid ranking")
        rows.append(dict(id=q["id"], source=q["source"], article=q["article"], ranked=ranked))
    peak = peak_bytes()
    metrics = summarize(rows)

    ordered = sorted(timings)

    def percentile(p):
        return ordered[math.ceil(p * len(timings)) - 1] / 1e6

    save(folder / "rankings.json", rows)
    save(folder / "latency_ns.json", timings)
    manifest = dict(
        method=method,
        split=split,
        inputs=PINS,
        n=len(rows),
        documents=len(corpus),
        python=platform.python_version(),
        system=platform.platform(),
        cpu=platform.processor(),
        threads=os.cpu_count(),
        metrics=metrics,
        peak_bytes=peak,
        index_bytes=size,
        build_s=seconds,
        p50_ms=percentile(0.5),
        p95_ms=percentile(0.95),
        qps=1e9 / fmean(timings),
        rankings_sha256=checksum(folder / "rankings.json"),
        model=encoder.metadata if encoder is not None else {},
        code={f.name: checksum(f) for f in Path(__file__).parent.glob("*.py")},
    )
    save(folder / "manifest.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("inputs", "code")}))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
