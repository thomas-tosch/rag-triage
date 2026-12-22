# Replay the single-passage study

Explore the [results](../benchmarks/004.md) in the [interactive demo](https://thomas-tosch.github.io/rag-triage/#generation) or open `demo/index.html` offline and select Generation. The following commands build a private report containing the actual prompts, passages and replies.

Use Windows x64 and CPython 3.12.10. Start with a [matching BGE index](reproduction.md#add-bge-and-hybrid-search) and about 3 GiB of additional disk space. The scripts download both models and the local CPU runtime. The confirmation server alone peaked at 9.14 GiB on a machine with 31.1 GiB RAM.

~~~powershell
.\scripts\prepare-pilot.ps1
.\scripts\prepare-large.ps1
$py = ".\.venv\Scripts\python.exe"
& $py -m benchmark.generate runs/replay004 freeze
& $py -m benchmark.generate runs/replay004 smoke
& $py -m benchmark.generate runs/replay004 development
& $py -m benchmark.generate runs/replay004 confirmation
& $py -m benchmark.generate runs/replay004 large
& $py -m benchmark.analyze runs/replay004
& $py scripts/build_demo.py --local runs/replay004
~~~

Open `runs/replay004/report.html`. In **Case explorer**, search for `572ab654be1ee31400cb81c6`. Expand **Exact input** on each side to see why only one prompt includes the Spanish deadline.

`freeze` needs a fresh folder. To resume an interrupted stage, repeat its command in the same folder. The runner reuses checkpoints only when the rendered prompt and model settings match. A changed plan requires a new run. Analysis needs the `large` stage even though confirmation uses Qwen3 0.6B.

If the SHA-256 of `data/bge/index.npy` differs, keep the original pin. Hardware and library changes can alter floating-point bytes. Treat that build as a separate replication.

## What the model saw

The [sampler](../benchmark/study.py) selected one positive question per article from the 442 SQuAD train articles, excluding smoke titles and checking source offsets. Development used 50 articles and confirmation used 300 others. Earlier retrieval work indexed those paragraphs as distractors. Near duplicates and pretraining exposure remain possible. All question sets have now been inspected.

The [protocol](../experiments/protocols.md#study-004) and sample hashes were fixed locally before inference. They entered Git alongside the results, so Git cannot establish their timing.

Each [prompt](../benchmark/pilot.py) puts the instruction, passage and question in one user message. The assistant prefix includes an empty thinking block. The renderer never receives the aliases.

| Condition | Passage shown to Qwen3 | Confirmation questions |
|---|---|---:|
| BM25 or hybrid | First search result from that method | 300 each |
| Reference | Full annotated paragraph | 300 |
| Empty | No passage | 300 |
| Mixed | Reference, blank line, then the highest-ranked different BM25 result | First 50 |
| Notice | Synthetic weather notice | First 50 |

Only the empty condition rules out passage evidence. Another paragraph may answer the question even when retrieval misses the annotated source.

## Scoring v2.0

[The scorer](../benchmark/scoring.py) normalizes Unicode to NFC, folds case, collapses whitespace and strips one final sentence mark after a word character. It checks the full response against each alias before testing refusal patterns. Only matches and mismatches count as attempts. Blanks and refusals score zero. For example, `ABSTAIN.` counts as a refusal here but failed the [pilot’s literal marker check](../benchmarks/pilot.md).

| Metric | Numerator | Denominator |
|---|---|---|
| Exact match | Whole-answer matches | All questions in the condition |
| Coverage | Attempts | All questions |
| Selective exact match | Matches | Attempts |
| Refusal rate | Recognized refusals | All questions |
| Source recovery at k | Annotated source in the first k | All questions |
| Conversion | Matches with the source supplied | Questions with the source supplied |

A zero denominator gives `null`. Token F1 takes the best alias score, twice the multiset token overlap divided by the combined token counts. Numeric tokens retain signs, decimal and date separators and percent marks. Refusals score zero. The mean includes every question. Contradictions can still score well on shared words.

On empty input, an unfamiliar refusal can count as an unsupported attempt. For a false-refusal rate, count only independently reviewed cases with sufficient evidence in the denominator. The study collected no citations.

The primary effect averages paired exact-match differences (hybrid minus BM25). The 95% interval uses 10,000 article-pair bootstrap draws, seed 17, and nearest-rank 2.5% and 97.5% endpoints. The exact two-sided McNemar test doubles the lower binomial tail for the smaller discordant count, capped at one. It assumes independent articles and exchangeable directions under the null. With no discordance the p-value is undefined. Other comparisons are descriptive.

In [004.json](../benchmarks/004.json), `transitions.source` keys give source presence for BM25 then hybrid. Each array counts neither answer matched, hybrid only, BM25 only and both. For example, `"01": [22, 8, 0, 0]` means hybrid alone supplied the source on 30 questions and gained eight matches.

## Runtime and timing

[llama.cpp b13435](https://github.com/ggml-org/llama.cpp/releases/tag/b13435) ran both [Q8_0 models](attribution.md) on Windows 11 build 26100, Ryzen 7 7800X3D and 31.1 GiB RAM. The [server](../benchmark/local.py) uses a temporary loopback port and per-process token, one slot, eight threads, temperature zero, seed 17, 4,096 context tokens and up to 48 new tokens. The runner passed `--no-context-shift` and `--no-cache-prompt` and set `cache_prompt=false` on requests. The runner sends token IDs including special tokens and rejects truncation or a token-count mismatch.

The server launched without an explicit `--cache-ram` setting. The saved small-model log contains 71 prompt-cache eviction warnings across runs. Those messages establish cache activity. They give no measure of its contribution to peak memory or its effect on answers.

Request time covers tokenization and completion. It excludes retrieval, startup, checkpointing and scoring. Throughput divides generated tokens by summed distinct request seconds. CPU time is cumulative for the server process. Development reuses smoke checkpoints, so its CPU field is the largest server total across starts. Peak memory is the largest sampled server peak working set, excluding Python. Output locks include timings. Compare input hashes and scores across replays.

## Reviewing answers

Give each reviewer a private copy of `blind.json`. Withhold the key, methods, scores and aliases. Analysis creates the template and `review-key.json` once and stops if either changes. Save annotations separately.

The batch pairs the original passage and empty context for the first 12 confirmation questions. Its 24 rows, sorted by opaque key, test the rubric. A study-wide rate needs a representative sample.

| When | Fields | Decision |
|---|---|---|
| Before reading the reply | `sufficiency`, `ambiguity` | Could a reader answer from this context alone? Record yes, no or unclear. Flag missing titles, ambiguous entities, dates, scope or precision. |
| After reading the reply | `refusal` | Yes, no or mixed. A refusal with a factual guess is mixed. |
| | `correctness` | Complete, partial, wrong, unclear or not applicable. Accept equivalent wording, dates and names only if the qualifiers survive. Reject contradictions and conflated entities. |
| | `unsupported`, `notes` | Mark yes if any substantive claim lacks support here, even if true elsewhere. Otherwise use no or unclear. Quote the decisive phrase in notes. |
| After locking those decisions and revealing aliases | `defect` | Flag incorrect references, missing aliases or defective questions. Keep original scores. |

A pure refusal is an error when the passage suffices and appropriate when it clearly does not. Report ambiguous cases separately in the review and retain them in the automatic score. Rates with no eligible cases are undefined.

Record reviewer role, rubric version, date and adjudication separately. Have two reviewers score independently, use a third to resolve disagreements, and report agreement by class before claiming calibration.

An AI assistant made the [preliminary assessments](../experiments/004-review.md). Independent human review is pending.

## Verifying saved checkpoints

Reanalysis reused all 825 confirmation requests. The rankings for all 300 questions, the summary, cases, three score files and review key matched the originals. A second analysis left both review files untouched.

To check an existing `runs/004` directory without inference, copy the saved inputs to a fresh destination and compare the files below. Substitute `runs/replay004` for `runs/004` if you ran the commands above.

~~~powershell
$dst = "runs/004-review-replay"
New-Item -ItemType Directory -Path $dst -ErrorAction Stop
Copy-Item -Path runs/004/small,runs/004/large,runs/004/*-lock.json,runs/004/*-plan.json,runs/004/ranks.json,runs/004/confirmation.json,runs/004/development.json -Destination $dst -Recurse
python -m benchmark.analyze $dst
python scripts/build_demo.py --local $dst
foreach ($f in 'summary.json','cases.json','confirmation-scores.json','development-scores.json','large-scores.json') {
    if ((Get-FileHash "runs/004/$f").Hash -ne (Get-FileHash "$dst/$f").Hash) { throw $f }
}
python scripts/build_demo.py
node --test tests/viewer.test.js
python -m unittest discover -s tests
~~~
