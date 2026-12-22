"""Install the built wheel outside the checkout and exercise both console commands."""

import json
import os
import subprocess
import tempfile
import venv
import zipfile
from pathlib import Path

(wheel,) = Path("dist").glob("*.whl")
with zipfile.ZipFile(wheel) as package:
    names = package.namelist()
    required = {"benchmark/report.html", "benchmark/004-review.json"}
    if not required.issubset(names) or any(
        name.startswith(("examples/", "data/", "runs/", "tests/", "docs/", "demo/"))
        for name in names
    ):
        raise SystemExit("wheel content mismatch")
examples = Path("examples").resolve()
with tempfile.TemporaryDirectory() as tmp:
    venv.create(tmp, with_pip=True)
    scripts = Path(tmp) / ("Scripts" if os.name == "nt" else "bin")
    suffix = ".exe" if os.name == "nt" else ""

    def invoke(name, *args):
        return subprocess.run(
            [scripts / (name + suffix), *args], check=True, cwd=tmp, capture_output=True
        ).stdout

    invoke("python", "-m", "pip", "install", "--no-index", wheel.resolve())
    invoke("rag-benchmark", "--help")
    report = json.loads(
        invoke(
            "rag-triage",
            examples / "gold.jsonl",
            examples / "guarded.jsonl",
            "--baseline",
            examples / "always.jsonl",
        )
    )
    if report["overall"]["passed"]["count"] != 12 or len(report["fixes"]) != 4:
        raise SystemExit("incorrect installed demo")
    mixed = subprocess.run(
        [
            scripts / ("rag-triage" + suffix),
            examples / "gold.jsonl",
            examples / "dropped.jsonl",
            "--baseline",
            examples / "always.jsonl",
            "--summary",
        ],
        cwd=tmp,
        capture_output=True,
        text=True,
    )
    if mixed.returncode != 1 or '"en-0"  context_drop' not in mixed.stdout:
        raise SystemExit("installed command missed the dropped timetable")
print("Clean wheel, CLI and synthetic comparison passed")
