| Embedder | Index build (ms/record) | Query embedding p50 / p95 / p99 (ms) |
|---|---|---|
| none (BM25 only) | 0.021 | — |
| ollama:all-minilm@1b226e2802db | cached | 6.6 / 17.0 / 43.2 |
| ollama:nomic-embed-text@0a109f422b47 | cached | 13.8 / 39.6 / 100.1 |

| Method | Search p50 / p95 / p99 (µs) |
|---|---|
| substring (Meshery today) | 11 / 16 / 21 |
| bm25 | 27 / 84 / 242 |
| dense (all-minilm) | 127 / 154 / 665 |
| hybrid (all-minilm) | 204 / 332 / 945 |
| dense (nomic-embed-text) | 214 / 259 / 732 |
| hybrid (nomic-embed-text) | 289 / 406 / 1018 |
| context packing, budget 1000 (hybrid (all-minilm)) | 276 / 813 / 1120 |
