# Data, runtimes and third-party rights

The [MIT license](../LICENSE) covers the project code, fixtures, demo scenarios and design. The source and wheel exclude external datasets, weights, runtime binaries and downloaded passages. The [paired scores](../benchmarks/004-pairs.csv) join public SQuAD 2.0 question IDs to measured ranks and outcome labels. They omit the questions, passages and model replies. Local reports can contain adapted material.

| Resource | Version and use | Terms |
|---|---|---|
| [Stanford SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) | 2.0, Rajpurkar, Jia and Liang, building on SQuAD and Wikipedia. Pooled, deduplicated and sampled for custom tasks. | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep attribution, modification notice and share-alike terms with adapted material. |
| [BAAI BGE small English](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) | v1.5, 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a, FP32 ONNX, local only | MIT |
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) | Q8_0, 23749fefcc72300e3a2ad315e1317431b06b590a | Apache 2.0 |
| [Qwen3 1.7B](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077) | Q8_0, 90862c4b9d2787eaed51d12237eafdfe7c5f6077 | Apache 2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/b13435) | b13435 CPU, Windows x64 | MIT for project code. Retain upstream notices for bundled components. |

Pinned files are listed in [the dataset loader](../benchmark/dataset.py), [the runtime and small model script](../scripts/prepare-pilot.ps1) and [the larger model script](../scripts/prepare-large.ps1).

Optional Python packages install separately. NumPy uses BSD terms with bundled notices, ONNX Runtime uses MIT and Hugging Face Tokenizers uses Apache 2.0. Transitive packages retain their own licenses, including certifi under MPL 2.0 and tqdm under MIT and MPL terms. The Windows lock pins versions only. Consult installed distribution metadata before bundling any environment.
