"""Optional local encoder. No remote model code or network calls."""

import os
import pickle
from pathlib import Path
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import onnxruntime as ort
import tokenizers
from tokenizers import Tokenizer

from .dataset import MODEL, ROOT, REVISION, checksum, read, save, verify

PREFIX = "Represent this sentence for searching relevant passages: "


class Dense:
    def __init__(self):
        for name, sha in MODEL.items():
            verify(ROOT / name, sha)
        self.tokenizer = Tokenizer.from_file(str(ROOT / "bge/tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 8
        self.model = ort.InferenceSession(
            str(ROOT / "bge/model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.metadata = dict(
            model="BAAI/bge-small-en-v1.5",
            revision=REVISION,
            tokenizer=tokenizers.__version__,
            numpy=np.__version__,
            runtime=ort.__version__,
            threads=8,
            prefix=PREFIX,
            precision="fp32",
            files=MODEL,
            corpus=checksum(ROOT / "corpus.json"),
            adapter=checksum(Path(__file__)),
        )

    def encode(self, texts):
        batch = self.tokenizer.encode_batch(texts)
        inputs = {
            key: np.asarray([getattr(t, field) for t in batch], dtype=np.int64)
            for key, field in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        cls = self.model.run(None, inputs)[0][:, 0, :]
        return cls / np.linalg.norm(cls, axis=1, keepdims=True), sum(
            bool(t.overflowing) for t in batch
        )

    def index(self, corpus, reuse):
        start = time.perf_counter()
        self.ids = sorted(corpus)
        path, meta = ROOT / "bge/index.npy", ROOT / "bge/index.json"
        if reuse:
            if not meta.exists():
                raise ValueError("run dense first to build the vector index")
            record = read(meta)
            if record["config"] != self.metadata:
                raise ValueError("incompatible vector index, rerun dense")
            verify(path, record["sha256"])
            self.vectors = np.load(path, allow_pickle=False)
            seconds, truncated = record["seconds"], record["truncated"]
        else:
            self.vectors = np.empty((len(corpus), 384), dtype=np.float32)
            ordered = sorted(
                range(len(self.ids)), key=lambda i: len(corpus[self.ids[i]])
            )
            truncated = 0
            for i in range(0, len(ordered), 16):
                idx = ordered[i : i + 16]
                values, count = self.encode([corpus[self.ids[j]] for j in idx])
                self.vectors[idx] = values
                truncated += count
                if i % 2048 == 0:
                    print(
                        f"{i}/{len(ordered)} passages, {time.perf_counter() - start:.1f}s",
                        flush=True,
                    )
            seconds = time.perf_counter() - start
            np.save(path, self.vectors, allow_pickle=False)
            save(
                meta,
                dict(
                    sha256=checksum(path),
                    seconds=seconds,
                    config=self.metadata,
                    truncated=truncated,
                ),
            )
        if not np.isfinite(self.vectors).all():
            raise ValueError("nonfinite embeddings")
        self.metadata.update(truncated=truncated, vectors=checksum(path), reused=reuse)
        self.size = path.stat().st_size + len(pickle.dumps(self.ids, protocol=5))
        return seconds

    def search(self, question):
        query, truncated = self.encode([PREFIX + question])
        if truncated or not np.isfinite(query).all():
            raise ValueError("invalid or truncated query")
        scores = self.vectors @ query[0]
        return [self.ids[i] for i in np.argsort(-scores, kind="stable")[:100]]
