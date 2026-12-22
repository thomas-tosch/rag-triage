# Study protocols

These are the plans used for studies 001–004. The protocols and results entered Git together. The commit dates cannot establish when the plans were written. All samples have since been inspected.

## Study 001

001 · English paragraph recovery · 2026-12-17

Frozen before ranking. Input structure, counts and span offsets inspected. No ranking or quality observations used for selection.

**Hypothesis.** Term rarity and length normalization together improve top-five recovery over distinct token overlap. Primary contrast is BM25 minus overlap on Hit@5. A useful gain requires at least +5 percentage points and a positive lower bound on a paired 95% article bootstrap interval. No parameters will be selected on evaluation data.

**Task.** SQuAD 2.0 train and dev, English. Pool exact unique paragraph bodies from both files (20,233). No titles, answer strings as features, metadata, or question fields in the index. SHA-256 of UTF-8 body is the ID. Keep all distractors. Require disjoint source titles and bodies across splits. Verify annotated slices. Ignore impossible questions (paragraph-local only), skip paragraphs lacking positives, exclude dev questions with normalized text seen in train. Order paragraphs and eligible questions by SHA-256 of "triage-001:" plus body ID or question ID. Take one per paragraph, skipping already selected normalized questions. Target 1,204 official dev paragraphs across 35 articles as our held-out evaluation. Smoke uses first 32 eligible train paragraphs against the same index. No training, no official test data. Freeze actual selections and hashes before scoring.

**Treatments.** Change only retrieval strategy. NFC, casefold, Unicode word runs, distinct query terms, no stemming or stop list. Overlap counts shared terms. BM25 k1=1.2, b=0.75, positive Lucene IDF. Optional matched exploratory contrasts versus BM25 if local inference works: BAAI/bge-small-en-v1.5 (5c38ec7c405ec4b44b94cc5a9bb96e735b38267a, FP32 CPU ONNX, instructed queries, normalized CLS, 512 tokens, exact cosine), and sum reciprocal ranks 1/(60+rank) over top 100 each of BM25 and BGE. No reranker in this run. Rank ties by ascending body hash, omit zero-overlap lexical candidates. Same full corpus, single query at a time, fixed order, warm up on three training queries. Time complete search through top 100 including encoding, exclude input loading and writing. Hybrid executes both searches. Measure serialized search index bytes, build seconds, p50/p95, serial QPS and process peak resident memory in separate processes. No GPU.

**Secondary.** Hit, macro recall and binary nDCG at 1/3/5/10, MRR@100, top-five fixes, regressions, shared misses. Per query one known source. Resample whole articles with replacement 10,000 times (Python Random seed 17), retaining query weights, percentile interval. Two-sided paired randomization of article delta signs (100,000 draws, seed 17, plus-one correction), assuming independent exchangeable clusters under the sharp null. Only the primary contrast is confirmatory. Inspect the first fix, loss and shared miss in frozen order. Validate by independent rescoring and repeated rankings.

**Limits.** Wikipedia questions written with the source in view, incomplete positives, possible model exposure, few independent articles, one machine and single timing pass. A miss can still answer the question. No generation, answerability, multilingual or causal claim. Future tuning requires a fresh holdout.

## Study 002

002 · Generation plumbing pilot · 17 December 2026

Registered before any generation. Hypothesis: supplying the original paragraph produces more normalized exact matches than supplying no passage. Primary endpoint is paired change in exact matches across the first eight training smoke questions. A gain of at least two with no non-abstention on empty input warrants further investigation, never a deployment recommendation. Secondary endpoints are exact ABSTAIN outputs, nonmatching answers, latency and process peak RAM. No statistical test or extrapolation.

Use the same eight queries with (1) BM25 rank one, (2) original paragraph, (3) empty evidence. Keep duplicates when the two paragraphs match. Vary only context. Use the complete body without a title. No selection by outcome. Fail on missing outputs, prompt truncation or runtime errors. Count every completed case. Keep raw completions and exact prompts locally. Treat refusals other than the literal marker as nonmatching. Gold spans do not guarantee standalone sufficiency. No false-abstention claim without separate review. Empty context has zero supplied evidence by construction. A response there is unsupported by the input even if memorized correctly.

Use Qwen/Qwen3-0.6B-GGUF revision 23749fefcc72300e3a2ad315e1317431b06b590a Q8_0 and llama.cpp b13435 Windows x64 CPU. Greedy decoding, temperature 0, seed 17, 4,096 context tokens, at most 48 new tokens, eight threads, thinking disabled. Single user message: "Use only the passage. Return the shortest exact span that answers the question. If the passage does not supply the answer, return ABSTAIN. Output nothing else." Then blank line, "Passage: {body}", newline, "Question: {question}". One fixed prompt. No citations requested. Independent single-request processes. Timing includes loading. Model and runtime downloads total approximately 667 MB. Allow 1 GiB additional storage. No GPU or service.

## Study 003

003 · Prompt sensitivity on the eight development questions

Exploratory follow-up registered after 002's refusal-only result and before running any alternate prompt. Baseline is the original conservative instruction. Hypothesis: minimal, structured extraction or explicit answerability wording can elicit at least two more gold exact matches without increasing empty-context answers. Report all three against baseline, no selection for release and no inference on these reused data. Retain the same 24 inputs, order, model, template, seed, CPU settings and completion budget. Only instruction wording changes. Repeat baseline to detect drift and verify prompt echo in the runtime log.

Primary metric is gold normalized exact matches out of eight, paired with empty-context outputs other than ABSTAIN out of eight as a guardrail. Report both the original literal marker and a secondary, punctuation-tolerant reading (case-insensitive ABSTAIN with optional final period only). No post hoc extraction of explanations. Count length-limited outputs. Fail on missing outputs, prompt mismatch or truncation. No semantic judge. The minimal prompt offers no refusal convention, so its empty-context risk is part of the treatment.

- Minimal: "Answer the question with a short phrase from the passage."
- Structured: "Task: span extraction. Source: the passage below. Output: copy just the answer words from the source, or ABSTAIN if no answer is present."
- Explicit: "Can the question be answered from the passage? If yes, write the answer using only words from the passage. If no, write ABSTAIN. Do not explain."

## Study 004

004 · Paired generation with a one-passage budget

Frozen 18 December 2026 before running new inference or inspecting new question outcomes. Preserve 001–003 unchanged. The question is whether switching from BM25 to hybrid changes normalized whole-answer accuracy under a fixed single-passage budget. A separate reference intervention checks what is left to investigate when a source is provided.

**Population.** Use only SQuAD 2.0 train articles outside the 32 smoke questions' articles. Exclude titles and normalized questions seen in official dev or smoke, nonpositive questions, duplicate normalized questions, shared bodies across articles, invalid spans, and bodies longer than 1,500 characters. Restrict to short extractive references of 1–8 whitespace words, no special prompt delimiters. Hash order by SHA-256 of UTF-8 "004:" plus title then question ID within article. Take one per article. First 50 articles for development, next 300 held for confirmation. No translations. Previous indexing of the common corpus and possible pretraining exposure remain limitations. No inspection or selection by held retrieval scores. Freeze IDs and hashes before running. A development query may retrieve held articles as distractors. Never use development outputs to tune this fixed comparison.

**Stages.** First six development examples under reference and empty inputs estimate throughput. Stop on truncation or configuration failure. Continue if projected primary run fits 45 minutes on this computer. All 50 development examples receive the reference and empty input with the explicit instruction. First 12 additionally receive minimal, structured and conservative variants from 003 on the same pair. Test Qwen3 1.7B Q8 on the first 12 explicit pairs if practical, development only. No configuration selection from these scores.

**Confirmation.** Qwen3 0.6B Q8_0 and explicit prompt throughout. Same pinned model, CPU llama.cpp b13435, no thinking, seed 17, greedy temperature 0, context 4096, 48 new tokens. Use one persistent local server and one slot. Verify tokenization and retain exact input. Reuse identical completions by prompt and configuration, accounting separately for physical calls. For all 300 compare rank one BM25 vs rank one hybrid from 001 and the complete original paragraph, plus empty input. For first 50 add a fixed unrelated synthetic weather notice and the original followed by the highest-ranked different BM25 passage. No title. Keep all outcomes including model failures to comply. Stop on incomplete inputs. Report truncations of outputs. Do not equate passage identity with verified sufficiency. Verify reference spans, then perform a separate assistant review of the first 12 original contexts before scoring. Leave human judgments pending. Empty is the primary structurally unsupported condition. The weather notice is a stress test, not a verified negative.

**Endpoints.** One primary contrast, paired hybrid minus BM25 mean v2 exact match (Unicode NFC, whitespace, case and sentence-final punctuation, no substring credit). Meaningful change requires magnitude ≥3 percentage points with a 95% paired article bootstrap interval excluding zero, two-sided exact sign test on discordant pairs at .05. At 300 independent articles, 10% discordance implies roughly ±3.6 points normal precision. Small effects can remain unresolved. Secondary descriptive endpoints include top-one and top-five recovery, F1, refusals, coverage, selective exact match, loss and gain counts, source-to-match conversion, reference vs mixed, empty non-refusals, resource cost. No multiple secondary significance tests. Never call non-refusals verified hallucinations. Do not infer semantic accuracy from exact match.

**Examples.** In fixed order show first exact loss and first gain, first source present refusal and first source rank improvement without exact recovery if available. Use a labeled synthetic analogue in public assets. Keep real text local. No cherry-picked substitutes.
