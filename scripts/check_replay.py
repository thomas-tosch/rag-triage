"""Check the exact sparse rankings against experiment 001."""

import json
import sys
from pathlib import Path

expected = json.loads(Path("benchmarks/001.json").read_text(encoding="utf-8"))
actual = json.loads((Path(sys.argv[1]) / "summary.json").read_text(encoding="utf-8"))
for method in ("overlap", "bm25"):
    for key in ("inputs", "split", "n", "rankings_sha256"):
        if actual["runs"][method][key] != expected["runs"][method][key]:
            raise SystemExit(f"{method} drift in {key}")
print("Matched experiment 001 sparse rankings")
