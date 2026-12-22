"""Run from the repository root with python -m benchmark."""

import argparse
from importlib.util import find_spec
import subprocess
import sys
from pathlib import Path

from .audit import audit
from .dataset import MODEL, ROOT, check_report_folder, fetch, prepare, verify
from .report import report
from .runner import PINS


def check_inputs(split: str, dense: bool) -> None:
    files = {f"{name}.json": PINS[name] for name in ("corpus", "smoke", split)}
    if dense:
        files.update(MODEL)
    for name, expected in files.items():
        path = ROOT / name
        if not path.is_file():
            command = "python -m benchmark prepare" + (" --dense" if dense else "")
            raise ValueError(f"missing {path}. Run {command} first.")
        verify(path, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("prepare").add_argument("--dense", action="store_true")
    for action in ("run", "report", "audit"):
        cmd = actions.add_parser(action)
        cmd.add_argument("folder", type=Path)
        cmd.add_argument("--split", choices=["smoke", "evaluation"], default="smoke")
        cmd.add_argument("--dense", action="store_true", help="include BGE and RRF")
        if action == "run":
            cmd.add_argument(
                "--max-loss",
                type=float,
                help="maximum absolute Hit@5 loss vs overlap for BM25 (0..1)",
            )
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare()
            if args.dense:
                fetch(MODEL)
            return 0
        methods = ["overlap", "bm25"] + (["dense", "hybrid"] if args.dense else [])
        if args.action == "audit":
            audit(args.folder, args.split, methods)
            return 0
        if args.action == "run":
            check_report_folder(args.folder)
            if args.dense and any(
                find_spec(module) is None for module in ("numpy", "onnxruntime", "tokenizers")
            ):
                raise ValueError("install the dense extra and run prepare --dense first")
            if args.folder.exists():
                raise ValueError("output already exists, choose a fresh run directory")
            if args.max_loss is not None and not 0 <= args.max_loss <= 1:
                raise ValueError("max-loss must be between zero and one")
            check_inputs(args.split, args.dense)
            args.folder.mkdir(parents=True, exist_ok=False)
            for method in methods:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "benchmark.runner",
                        method,
                        args.split,
                        str(args.folder / method),
                    ],
                    check=True,
                )
        summary = report(args.folder, args.split, methods)
        if args.action == "run" and args.max_loss is not None:
            return int(summary["contrasts"]["bm25"]["delta"] < -args.max_loss)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
