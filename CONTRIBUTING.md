# Contributing

The [trace checker](README.md#try-it) runs with Python 3.12+ and the standard library. For development, create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on POSIX. Use Node 20+ for viewer tests.

~~~sh
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-build-isolation
~~~

## Checks

Run from the checkout root with a clean `dist/`. The wheel check expects exactly one wheel and tests both installed commands outside the checkout.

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

Edit [the viewer](scripts/viewer.html) and [comparison helpers](scripts/comparison.js), then rebuild [the demo](demo/index.html). Review the generated diff. The dense cache checks [the adapter](benchmark/dense.py) byte for byte. Even formatting changes invalidate it.

Keep model and dataset adapters outside the offline evaluator. For a scoring change, include a synthetic case showing the old and new labels, the denominator and what happens when it is zero.

For a new study, commit the protocol and manifest digest before inference. All previous samples are observed, including the 50 development and 300 confirmation articles. Use fresh source groups for confirmation. See the [original protocols](experiments/protocols.md) and [redistribution terms](docs/attribution.md).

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

## Distribution

Install the wheel in a clean environment and check both commands with `scripts/check_wheel.py`. Inspect the source archive for traces, downloaded text, weights and private reviews. Rebuild the demo from the extracted archive and compare its SHA-256 with the checkout. The manual Pages workflow publishes only `demo/index.html`. Local HTML reports embed every record, even when filtered.
