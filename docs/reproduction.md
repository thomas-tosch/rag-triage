# Reproduce the retrieval benchmark

The [original run](../benchmarks/001.md) used CPython 3.12.10 on Windows x64. Allow about 1 GB for the full setup. Run from the checkout root. Preparation downloads missing files and verifies their hashes. Search and audit run offline.

## Token overlap and BM25

The sparse run uses the standard library. Choose fresh paths under `runs/` or outside the checkout. The reports contain source passages. Smoke uses 32 training questions and evaluation uses 1,204 dev questions.

~~~powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m benchmark prepare
& $python -m benchmark run runs/smoke
& $python -m benchmark run runs/sparse --split evaluation --max-loss 0
& $python -m benchmark audit runs/sparse --split evaluation
& $python scripts/check_replay.py runs/sparse
~~~

`--max-loss 0` exits 1 if BM25 trails token overlap on Hit@5 in this run.

`audit` checks inputs, ranking hashes and IDs, query alignment, timings and scores. It rescans the corpus for the first 32 questions. `check_replay.py` compares inputs, split, sample size and sparse ranking hashes with [study 001](../benchmarks/001.json).

## Add BGE and hybrid search

Continue in the same PowerShell session. The [Windows lock](../requirements-dense.lock) pins package versions. The encoder download is 134 MB. Only one process should build the shared index at a time.

~~~powershell
& $python -m pip install --only-binary=:all: -r requirements-dense.lock
& $python -m benchmark prepare --dense
& $python -m benchmark run runs/full --split evaluation --dense
& $python -m benchmark audit runs/full --split evaluation --dense
& $python -m benchmark report runs/full --split evaluation --dense
~~~

Open `runs/full/report.html`. The last command rebuilds that file and `summary.json` from each method’s `manifest.json`, `rankings.json` (up to 100 IDs per question) and `latency_ns.json`.

Match `--split` and `--dense` to the saved run. Dense audit recomputes fusion from stored rankings. It cannot verify the encoder independently. Check the ranking hashes before comparing timings, since CPU kernels can change near ties.

## Corpus and sampling

[Preparation](../benchmark/dataset.py) pins SQuAD 2.0 and BGE. The [runner](../benchmark/runner.py) also checks the prepared files. See [attribution and redistribution](attribution.md) for the source terms.

| Source file | SHA-256 |
|---|---|
| [train](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json) | 68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002 |
| [dev](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json) | 80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8 |

Deduplication reduced 19,035 train paragraphs to 19,029 bodies. Adding all 1,204 dev paragraphs produced the 20,233-body index. Queries and documents carry no title into search.

Of 11,873 dev questions, 5,945 were marked impossible for their original paragraph. The [sampling protocol](../experiments/protocols.md#study-001) starts from the other 5,928, excludes train question overlaps and selects one positive question per dev paragraph. Each paragraph has equal weight. Smoke and evaluation share an index but have disjoint source titles and bodies. Both splits have been inspected.

## Ranking and scoring

| Method | Implementation |
|---|---|
| Token overlap | Count distinct shared terms. Both sparse methods omit zero scores. |
| BM25 | Sum one contribution per distinct query term with [Lucene IDF](https://lucene.apache.org/core/9_11_0/core/org/apache/lucene/search/similarities/BM25Similarity.html), exact token lengths, k1 = 1.2 and b = 0.75. |
| BGE small v1.5 | Encode documents in length-sorted batches of 16 and queries individually. Use a 512-token limit and exact dot products of normalized 384-dimensional CLS vectors. |
| Hybrid | Sum `1 / (60 + rank)` over the BM25 and BGE top 100. An absent ID contributes zero. |

Ties break by body hash. For a term occurring `f` times in a document of relative length `L = length / mean length`, with document frequency `df` across `N` documents, the BM25 contribution is `ln(1 + (N - df + 0.5)/(df + 0.5)) × 2.2f / (f + 1.2(0.25 + 0.75L))`.

[Metrics](../benchmark/metrics.py) average over all selected questions. The scorer rejects missing judgments, duplicate results and empty samples. Unjudged passages receive zero credit.

- Hit@k counts any relevant result in the first k. Recall@k divides the number found by the number judged relevant. With one labeled paragraph they coincide.
- nDCG@k sums `1 / log2(rank + 1)` for relevant hits and divides by the ideal sum at that cutoff. MRR@100 averages the reciprocal of the first relevant rank, with zero for misses.
- A top-five fix moves from miss to hit. A regression does the reverse. The bootstrap resamples whole articles and needs at least two groups. It captures article variation on this index. Only the planned overlap-to-BM25 comparison has a p-value.

## Cost measurements

Build time covers tokenization and indexing, excluding model startup and serialization. Sparse size is the protocol-5 pickle length. Dense size includes the NPY array and serialized IDs. Hybrid reuses the saved vectors and adds their original build time to its BM25 build. Peak RAM is the process peak working set through search, including setup, measured separately per method.

After three warm-up queries, timing covers encoding through the top 100, including both searches for fusion. Percentiles use nearest ranks. Throughput divides query count by summed search time, excluding scoring, validation and file I/O. The single CPU pass had no controls for power, cache state or background load.

## Comparing an existing run

For the original dense run, use `python -m benchmark audit runs/001 --split evaluation --dense`. The first sparse results predate the final CLI, so code hashes differ. A missing final newline in the JSON serializer broke the corpus checksum during replay. Restoring it reproduced all three input hashes and both sparse rankings.
