# Prompt pilot · When a period changes the score

The conservative prompt produced `ABSTAIN` or `ABSTAIN.` on all 24 calls. The original scorer accepted only the first spelling. Allowing the period raises recognized refusals from 7/8 to 8/8 on the original paragraphs and from 6/8 to 8/8 on BM25 results.

[Study 002](../experiments/protocols.md#study-002) tested the conservative prompt first. [Study 003](../experiments/protocols.md#study-003) then tested three alternatives on the same eight training questions. None met the target of two additional exact matches on the original paragraphs without more empty-input replies outside the refusal format.

| Instruction | Gold exact | BM25 exact | Gold literal refusals | Empty literal refusals | Empty non-marker outputs | Median gold wall s |
|---|---:|---:|---:|---:|---:|---:|
| Conservative | 0 | 0 | 7 | 8 | 0 | 0.83 |
| Minimal | 0 | 0 | 0 | 0 | 8 | 0.93 |
| Structured | 0 | 0 | 0 | 1 | 7 | 0.97 |
| Explicit answerability | 1 | 0 | 3 | 6 | 2 | 0.85 |

All counts are out of eight. Gold means the original paragraph. The table preserves the literal refusal rule after trimming whitespace. Exact match compares the whole response after NFC, case folding and whitespace normalization. Two minimal-prompt replies described missing information in prose, so eight empty-input format failures do not imply eight factual claims.

The conservative replay reproduced 24/24 completions. All 96 comparison calls passed the prompt echo check. Inputs used 36–346 of 4,096 tokens, with 48 reserved for output. No completion hit the limit. BM25 ranked the source first on 2/8 questions, giving identical retrieved and gold inputs on those pairs.

## Three cases worth checking

| Case ID | What the score misses |
|---|---|
| `56dfa2bc38dc42170015214d` | The paragraph identifies nonimaging optics as the way to control LED emissions. Conservative returned `ABSTAIN.` while Explicit gave the reference term and declined on empty input. Minimal put the term in a sentence and lost exact credit. |
| `5729a094af94a219006aa589` | The passage gives a lower bound above 150 West Virginia peaks. Minimal answered 150, dropping the qualifier. Conservative declined on both identical inputs. |
| `5726c1e7708984140094d0a2` | The reference describes the Romans leaving Utrecht around 275. A bare 275 failed whole-answer matching. |

These unblinded examples explain why the [later scorer](../docs/generation.md#scoring-v20) keeps the original response and recognizes more refusal forms. Estimating false refusals requires independent review of the supplied evidence.

## Reproduce

[Prepare SQuAD](../docs/reproduction.md) on Windows x64 with CPython 3.12. Use fresh output folders. The [download script](../scripts/prepare-pilot.ps1) pins [Qwen3 0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) and [llama.cpp b13435](https://github.com/ggml-org/llama.cpp/releases/tag/b13435). The [adapter](../benchmark/pilot.py) uses eight CPU threads, greedy decoding, seed 17 and an assistant prefill that suppresses thinking.

~~~powershell
.\scripts\prepare-pilot.ps1
.\.venv\Scripts\python.exe -m benchmark.pilot runs/002
foreach ($variant in 'conservative','minimal','structured','explicit') {
    .\.venv\Scripts\python.exe -m benchmark.pilot "runs/003/$variant" --variant $variant --verify-echo
}
.\.venv\Scripts\python.exe -m benchmark.prompt_audit runs/002 runs/003
~~~

Open `runs/003/report.html` for all 96 prompts and replies. Each variant folder records outputs, source IDs, per-call times, token counts and peak working set. Timing includes startup and weight loading but excludes search and scoring. The child process peaked at about 1.13 GiB. [003.json](003.json) preserves both scoring rules, hashes and costs.
