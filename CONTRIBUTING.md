# Contributing

The [trace checker](README.md#try-it) needs only Python 3.12+. To work on the project, create a virtual environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on POSIX. The viewer tests need Node 20+.

~~~sh
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-build-isolation
~~~

## Checks

Run from the checkout root with an empty `dist/`. The last step installs the wheel in a temporary environment and runs both commands outside the checkout.

~~~sh
python examples/demo.py
python scripts/build_demo.py
node --test tests/viewer.test.js
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
mypy benchmark/scoring.py benchmark/metrics.py benchmark/retrieval.py
python -m build --no-isolation
python scripts/check_wheel.py
~~~

Edit [viewer.html](scripts/viewer.html) or [comparison.js](scripts/comparison.js), then rebuild [the demo](demo/index.html). The dense cache pins [dense.py](benchmark/dense.py) byte for byte. Even formatting changes invalidate it.

Keep the evaluator dependency-free and use synthetic traces in CI. For scoring changes, show the old and new labels and test what happens when the denominator is zero.

All existing splits have been inspected. For a new confirmation run, reserve fresh articles and commit the [protocol](experiments/protocols.md) and manifest digest before inference.

## Troubleshooting

| Symptom | Check |
|---|---|
| Run folder already exists | Choose a new folder for 001 or the 004 freeze step. Resume an interrupted inference stage in its existing folder. |
| Prepared files missing | Run [preparation](docs/reproduction.md) at the checkout root. |
| Checksum mismatch | Set the suspect file aside and verify the upstream revision before downloading it again. Keep the published hash. |
| Dense import fails | Check the Windows x64 interpreter, [locked dependencies](requirements-dense.lock) and which `benchmark` package Python imports. |
| Vector cache rejected | Check the dense run, Python version, adapter bytes and numerical libraries. A different vector digest needs separate validation. |
| Model server fails | Check the local runtime log, free RAM, Windows runtime support and loopback access. |
| Windows wheel check fails under a path containing `#!` or braces | Set `TEMP` and `TMP` to an existing plain directory for that shell, then retry `python scripts/check_wheel.py`. |
| Unexpected regression | Look up the case ID and compare the delivered text, corpus version and baseline trace. |

Before distributing a build, check the [data and model terms](docs/attribution.md), inspect the source archive for private inputs and confirm the extracted demo rebuilds to the same SHA-256. Pages serves only `demo/index.html`. Local reports embed every row, even when filtered.
