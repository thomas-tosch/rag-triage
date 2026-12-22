# Checking a pair of traces

Log passage IDs twice, once after retrieval and once after assembling the prompt. Without that second list you can’t distinguish a search miss from a passage dropped during truncation. Use the same questions and corpus version for both runs. The checker cannot detect a document edited under an existing ID.

~~~sh
python rag_triage.py examples/gold.jsonl examples/guarded.jsonl --baseline examples/always.jsonl -k 3
~~~

Add `--summary` for pass counts. With a baseline it also shows Hit@k, each regression ID and label, and counts of changed failure labels. Hit@k is undefined when there are no answerable cases. The default JSON includes both sets of per-case labels. The installed command is `rag-triage` with the same arguments. Drop `--baseline` to score a single run.

## Input

Each UTF-8 JSONL file needs one object per case, with exactly the fields shown. IDs must be unique within a file and match across files. Strings must be nonblank and array entries unique.

**Gold** lists acceptable answers and the passage IDs that support them. Any one of those passages must be enough to answer the question.

~~~json
{"id":"q1","lang":"en","question":"When does the ferry leave?","answers":["08:15","8:15"],"evidence":["schedule"]}
~~~

**Trace** records ranked IDs in `retrieved` and the IDs still present after filtering and truncation in `context`. Every context ID must appear in the first `k` results (default 3). An abstention requires `"answer": null` and an empty citation list.

~~~json
{"id":"q1","retrieved":["schedule","map"],"context":["schedule"],"answer":null,"citations":[]}
~~~

This case gets `false_abstention`. Change `context` to `["map"]` and it becomes `context_drop`. Remove `schedule` from `retrieved` as well and it becomes `retrieval_miss`.

## Reading the report

The [checker](../rag_triage.py) stops at the first failed check. A wrong answer with a bad citation gets `answer_mismatch`. Fix the answer and the next run will expose the `citation_error`. Both versions failed, so that change alone leaves CI green.

| Label | Condition |
|---|---|
| `retrieval_miss` | No approved ID in the top k |
| `context_drop` | No approved ID in the delivered context |
| `false_abstention` | The model abstained with an approved passage present |
| `answer_mismatch` | The full answer matches no alias after Unicode NFC, case folding and whitespace normalization |
| `citation_error` | Citations are missing or include an ID outside the intersection of delivered and approved IDs |

For a known negative, set both `answers` and `evidence` to `[]`. Any non-null answer gets `unsupported_answer`. All passing cases get `ok`.

Each SHA-256 covers the bytes read while parsing that file, including any UTF-8 BOM and original line endings. The JSON includes per-case labels and these rates in `overall` and `by_language`. A zero denominator gives `"rate": null`.

| Field | Numerator | Denominator |
|---|---|---|
| `passed` | Cases labeled `ok` | All cases |
| `hit_at_k` | At least one approved ID in the top k | Answerable cases |
| `false_abstention` | Abstentions with approved evidence | Answerable cases with approved evidence in context |
| `unsupported_answer` | Non-null answers to negatives | Known negatives |

IDs alone cannot establish that the text supports an answer. Tasks that require combining several passages fall outside this schema. The separate [generation scorer](generation.md) handles refusal wording and terminal punctuation differently.

## CI behavior

With a baseline, one `ok` → failure exits 1 even if other questions improve. Exit 0 means every passing case stayed green. Without a baseline, any valid report exits 0. Invalid inputs exit 2.

In a synthetic test, all eight answerable cases changed from `answer_mismatch` to `retrieval_miss`. Hit@3 fell from 8/8 to 0/8 while the pass count stayed at 4/12. The summary groups changes between failure labels under `Still failing`. Compare the two `cases` maps in JSON for the IDs.

The [ferry fixture](../examples/demo.py) has two documents per language, so Hit@3 stays at 8/8 by construction. Abstaining on ties reduces unsupported answers from 4/4 to 0/4. The `dropped.jsonl` variant removes the timetable from the prompt for `en-0`, leaving 11/12 passes.

For Python callers, load both files with the schema before calling `evaluate`.

~~~python
from pathlib import Path
from rag_triage import GOLD, TRACE, evaluate, load

gold = load(Path("examples/gold.jsonl"), GOLD)
candidate = load(Path("examples/guarded.jsonl"), TRACE)
report = evaluate(gold, candidate, k=3)
~~~
