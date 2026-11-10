| Embedder | Index build (ms/record) | Query embedding p50 / p95 / p99 (ms) |
|---|---|---|
| none (BM25 only) | 0.019 | — |
| ollama:all-minilm@1b226e2802db | cached | 7.0 / 27.9 / 44.0 |
| ollama:nomic-embed-text@0a109f422b47 | cached | 13.6 / 19.8 / 30.4 |

| Method | Search p50 / p95 / p99 (µs) |
|---|---|
| substring (Meshery today) | 10 / 14 / 16 |
| bm25 | 27 / 85 / 280 |
| dense (all-minilm) | 125 / 152 / 607 |
| hybrid (all-minilm) | 201 / 324 / 904 |
| dense (nomic-embed-text) | 207 / 220 / 653 |
| hybrid (nomic-embed-text) | 288 / 398 / 926 |
| context packing, budget 1000 (hybrid (all-minilm)) | 244 / 584 / 964 |
