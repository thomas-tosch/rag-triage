# Checking your own traces

Save the ranked passage IDs before filtering and the IDs left in the final prompt. Use the same questions and corpus version for both runs. If a document changes under the same ID, the checker can’t tell.

~~~sh
python rag_triage.py examples/gold.jsonl examples/guarded.jsonl --baseline examples/always.jsonl -k 3
~~~

This writes JSON to stdout. Add `--summary` for a terminal report or drop `--baseline` to score just the candidate. The installed command is `rag-triage`.

## Input

Each file is UTF-8 JSONL with one object per case. Use exactly the fields below. The files must have the same IDs, each appearing once. Strings must be nonblank and array entries unique.

The gold row lists answer aliases and supporting passages. A single listed passage must suffice.

~~~json
{"id":"q1","lang":"en","question":"When does the ferry leave?","answers":["08:15","8:15"],"evidence":["schedule"]}
~~~

The trace below records an abstention. Set `answer` to `null` and leave `citations` empty. Every ID in `context` must appear in the first `k` retrieved results (default 3).

~~~json
{"id":"q1","retrieved":["schedule","map"],"context":["schedule"],"answer":null,"citations":[]}
~~~

Here the model saw `schedule`, so the abstention gets `false_abstention`. Change `context` to `["map"]` and the label becomes `context_drop`. Remove `schedule` from `retrieved` too and it becomes `retrieval_miss`.

## Reading the report

The [checker](../rag_triage.py) reports the first failed check. A wrong answer with a bad citation gets `answer_mismatch`. Correct the answer and the next run exposes the `citation_error`.

| Label | Condition |
|---|---|
| `retrieval_miss` | No approved ID in the top k |
| `context_drop` | No approved ID in the delivered context |
| `false_abstention` | The model abstained with an approved passage present |
| `answer_mismatch` | The full answer matches no alias after Unicode NFC, case folding and whitespace normalization |
| `citation_error` | Citations are missing or include an ID outside the intersection of delivered and approved IDs |

For a known negative, set both `answers` and `evidence` to `[]`. Any non-null answer gets `unsupported_answer`. All passing cases get `ok`.

Each SHA-256 covers the exact bytes parsed, including any UTF-8 BOM and line endings. Rates appear in `overall` and `by_language`. A zero denominator gives `null` in JSON and an undefined Hit@k in the summary.

| Field | Numerator | Denominator |
|---|---|---|
| `passed` | Cases labeled `ok` | All cases |
| `hit_at_k` | At least one approved ID in the top k | Answerable cases |
| `false_abstention` | Abstentions with approved evidence | Answerable cases with approved evidence in context |
| `unsupported_answer` | Non-null answers to negatives | Known negatives |

A citation check only verifies IDs. Assessing the text itself or reasoning across passages needs a different evaluation. The [generation study](generation.md#scoring-v20) also uses different punctuation and refusal rules.

## CI behavior

With a baseline, one new failure exits 1 regardless of how many other cases improved. A valid standalone report always exits 0. Invalid input exits 2.

There’s a blind spot in the exit code. In one synthetic comparison all eight answerable cases went from `answer_mismatch` to `retrieval_miss`. Hit@3 fell from 8/8 to 0/8, but the same four cases passed and the command exited 0. Check `Still failing` for these transitions and compare the two `cases` maps in JSON for the IDs.

In the [README example](../README.md#try-it), Hit@3 stays at 8/8 because each language has just two documents. Abstaining on ties removes all four unsupported answers. Dropping the timetable for `en-0` breaks one previously passing case.

## From Python

~~~python
from pathlib import Path
from rag_triage import GOLD, TRACE, evaluate, load

gold = load(Path("examples/gold.jsonl"), GOLD)
candidate = load(Path("examples/guarded.jsonl"), TRACE)
report = evaluate(gold, candidate, k=3)
~~~
