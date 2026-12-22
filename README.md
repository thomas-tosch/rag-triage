# RAG Triage

Compare two saved RAG traces and fail CI if a previously passing question breaks. The checker runs offline with Python 3.12+ and the standard library.

In this [synthetic example](examples/demo.py), the pass count improves from **8/12 to 11/12**. CI still fails because the candidate can no longer answer [“When does the ferry to Elm leave?”](examples/routes.txt)

| Trace for `en-0` | [Baseline](examples/always.jsonl) | [Candidate](examples/dropped.jsonl) |
|---|---|---|
| Retrieved IDs | `en-a`, `en-b` | `en-a`, `en-b` |
| IDs in context | `en-a` | None |
| Answer | `08:15` | Abstained |

Both runs ranked the timetable first. The candidate dropped it while assembling the prompt. The checker flags [`context_drop`](docs/traces.md#reading-the-report) before it evaluates the answer.

## Try it

Run from the repository root.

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

With a baseline, exit 0 means every previously passing case still passes. Check Hit@k and `Still failing` for changes on cases that already failed. Omit `--summary` for JSON. See [trace format and exit codes](docs/traces.md) to use your own runs.

## BM25 and hybrid search

In a [300-question study](benchmarks/004.md), Qwen3 0.6B saw the first passage returned by each retriever. Hybrid search ranked the annotated source first more often than BM25 (233 vs. 214). Exact matches went from 53 to 58, with [nine gains and four losses](benchmarks/004-pairs.csv). Supplying the annotated passage directly gave 68 matches.

BM25 stays the baseline. The gain of 1.67 percentage points missed the three-point target and the 95% interval included zero (−0.67 to +4.00). Search latency at p95 rose from 14.56 to 20.90 ms on this machine.

The [study scorer](docs/generation.md#scoring-v20) accepts `Article 91.` for `Article 91`. The CLI keeps the period and checks citations, which the study never collected.

[![The model saw Jordan’s six-month deadline after Spain’s 15-day deadline dropped to second place](docs/generation.jpg)](benchmarks/004.md#article-91-or-article-93)

Open [demo/index.html](demo/index.html) locally to compare [retrieval cutoffs](docs/overview.jpg) or inspect six synthetic cases. The [retrieval benchmark](benchmarks/001.md) used 1,204 questions from 35 articles, a different sample from the answer study.

[Reproduce retrieval](docs/reproduction.md) · [Prompt pilot](benchmarks/pilot.md) · [Replay generation](docs/generation.md) · [Contributing](CONTRIBUTING.md) · [License](LICENSE) · [Data and model terms](docs/attribution.md)
