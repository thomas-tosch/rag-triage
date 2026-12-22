# RAG Triage

RAG Triage compares two saved RAG traces and fails CI if a previously passing question breaks. It runs on Python 3.12+ with no dependencies.

In the [ferry example](examples/demo.py), **11 of 12 questions pass**, up from eight. CI still fails because the new run can’t answer [“When does the ferry to Elm leave?”](examples/routes.txt)

**[Open the interactive demo](https://thomas-tosch.github.io/rag-triage/#trace)** to see where the timetable went missing and put it back.

| Trace for `en-0` | [Baseline](examples/always.jsonl) | [Candidate](examples/dropped.jsonl) |
|---|---|---|
| Retrieved IDs | `en-a`, `en-b` | `en-a`, `en-b` |
| IDs in context | `en-a` | None |
| Answer | `08:15` | Abstained |

The timetable (`en-a`) still ranks first. It disappears between retrieval and the prompt. That’s a [`context_drop`](docs/traces.md#reading-the-report).

## Try it

Run this from the checkout root. The traces are synthetic.

~~~sh
python rag_triage.py examples/gold.jsonl examples/dropped.jsonl --baseline examples/always.jsonl --summary
~~~

~~~text
8/12 -> 11/12 passed
Fixes: 4   Regressions: 1
Hit@3: 8/8 -> 8/8
"en-0"  context_drop
~~~

This exits **1**. All four fixes come from abstaining on the same question about an unlisted route in four languages. With the timetable restored, the comparison exits **0**.

~~~sh
python rag_triage.py examples/gold.jsonl examples/guarded.jsonl --baseline examples/always.jsonl --summary
~~~

For [your own traces](docs/traces.md), record passage IDs before and after context assembly. Omit `--summary` for JSON. A green check means every previously passing question still passes. Retrieval can still get worse on cases that already failed.

## What happens when the top result changes?

In a [separate study](benchmarks/004.md), Qwen3 0.6B saw just the first passage. Hybrid search put the annotated paragraph first on 233 of 300 questions, up from 214 with BM25. Exact matches went from 53 to 58 ([nine gains, four losses](benchmarks/004-pairs.csv)). Supplying the annotated passage directly gave 68 matches.

BM25 stays the baseline. The gain was 1.67 percentage points, short of the three-point target. The 95% interval crossed zero (−0.67 to +4.00). Search time at p95 rose from 14.56 to 20.90 ms on this machine.

The [study scorer](docs/generation.md#scoring-v20) accepts `Article 91.` for `Article 91`. The trace checker keeps the period and requires citations. The study collected no citations.

[![The model saw Jordan’s six-month deadline after Spain’s 15-day deadline dropped to second place](docs/generation.jpg)](https://thomas-tosch.github.io/rag-triage/#generation)

The [retrieval benchmark](benchmarks/001.md) compares four search methods on a different set of 1,204 questions. [Explore both studies](https://thomas-tosch.github.io/rag-triage/#overview) or open `demo/index.html` offline.

[Reproduce retrieval](docs/reproduction.md) · [Prompt pilot](benchmarks/pilot.md) · [Replay generation](docs/generation.md) · [Contributing](CONTRIBUTING.md) · [License](LICENSE) · [Data and model terms](docs/attribution.md)
