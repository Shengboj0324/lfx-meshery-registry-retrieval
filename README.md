# Meshery registry retrieval

This project is a retrieval prototype for [Meshery](https://github.com/meshery/meshery)'s registry ([meshery/meshery#20995](https://github.com/meshery/meshery/issues/20995)). It covers four things:

- **Stable identity.** Real model, component and relationship definitions are indexed under keys that survive restarts.
- **Measured ranking.** Keyword, embedding and hybrid ranking are compared against today's search on 53 graded queries.
- **Bounded context.** Context is returned within a token budget, with an explanation for every rank.
- **Consistency.** The index is kept in step with the registry, so a changed or removed version is never returned.

Similar records are never presented as a valid design: validity remains Meshery's policy engine's decision.

Baseline: [`e7d948c`](https://github.com/meshery/meshery/commit/e7d948c7e166ad6d9fe4ac4514a30619b431d54d). The corpus is 7 stable model versions: Kubernetes v1.37.1, kube-prometheus-stack, Istio, Kyverno, cert-manager, KEDA and Linkerd. That is 364 records, of which 142 are components, 73 are `*List` kinds and 149 are relationships.

## Results

On the 48 judged queries ([details](docs/evaluation.md), [full report](results/report.md)):

| Method | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs BM25 [95 % CI] |
|---|---|---|---|---|
| substring, which is **Meshery today** | 0.069 | 0.067 | 0.067 | −0.583 [−0.704, −0.449] |
| BM25 | 0.767 | 0.585 | 0.650 | — |
| dense (all-minilm) | **0.872** | **0.664** | **0.742** | +0.093 [−0.004, +0.194] |
| hybrid (BM25 + all-minilm, RRF) | 0.816 | 0.657 | 0.721 | **+0.071 [+0.019, +0.125]** |
| dense (nomic-embed-text) | 0.729 | 0.634 | 0.675 | +0.025 [−0.047, +0.102] |

**What this shows:**

- **Today's search is name substrings only.** Meshery matches `display_name LIKE %q%`, which finds nothing for a kind name like `HorizontalPodAutoscaler` (the display name has spaces), an intent, or a relationship.
- **Keyword and embedding search fail in opposite places.** BM25 wins on exact identifiers (1.00 vs 0.31–0.63 for dense), and embeddings win on paraphrases ("store a database password" → `Secret`: 1.00 vs 0.00).
- **Only hybrid's gain is significant, and fusion has a cost.** Hybrid is the only method whose gain over BM25 has a confidence interval excluding zero. But reciprocal rank fusion drops answers that only one ranker finds: those paraphrases score 0.00 with hybrid.
- **The larger embedding model was worse** on this corpus.
- **Some intents fail everywhere.** "block containers that run as root" fails with every method: what a policy *does* is not in the schema text.
- **Every method returns something for impossible queries.** On the five queries with no answer ("AWS Lambda function"), BM25 returns a top hit for four and both embedding models for all five, so similarity cannot stand in for validity.

| Latency | p50 | p95 |
|---|---|---|
| query embedding (all-minilm, Ollama) | 7.0 ms | 27.9 ms |
| hybrid search over 364 records | 0.20 ms | 0.32 ms |
| budgeted context packing | 0.24 ms | 0.58 ms |

## What it does

- **Stable keys** replace Meshery's per-registration random UUIDs:
  - `component:{model}@{modelVersion}/{kind}@{apiVersion}`, the natural key Meshery deduplicates on;
  - `relationship:…/{kind}.{type}.{subType}/{sha256(selectors)[:12]}`.
- **Searchable text.** Each record's text is built from the schema description and spec fields, since the top-level description is empty for every Kubernetes component. Relationship type comes from the JSON content, not the file name; some file names are wrong.
- **Four rankers** sit behind the same filters (type, model, version, apiVersion, `*List` excluded): substring, which is today's behaviour; BM25 with $k_1 = 1.2$, $b = 0.75$ and kind ×3; dense cosine; and RRF hybrid. Every hit explains itself with per-term BM25 contributions, cosine, its rank in each list, RRF and the filters applied.
- **Context under a budget.** It packs the hybrid top 20 greedily by score, with full or compact forms, and adds only registered relationships whose selectors name two packed kinds, ahead of weaker records. It reports `tokensUsed ≤ B`, what was dropped, and `validity: "not-validated"`, pointing to `POST /api/registry/relationships/evaluate` ([example](results/context-example.json)).
- **Consistency.** A content hash per record means unchanged records are never re-embedded. Upsert and delete maintain the BM25 statistics, and `Reconcile` brings the index in line with the registry. An incremental index equals a rebuild to within $10^{-9}$ across 50 random histories. After reconciling Kubernetes v1.36.1 → v1.37.1, the six kinds that changed apiVersion are returned only at the new version, by every ranker.

Design and formulas: [docs/design.md](docs/design.md).

## Running

Requires Go 1.24 or newer. Ollama is only needed to re-embed; the committed vectors in `eval/embeddings` reproduce every quality number without it.

Sparse-checkout the 8 model versions (about 40 MB) into `.upstream/`:

```bash
./scripts/fetch_corpus.sh
```

Run the unit, consistency and packing tests:

```bash
go test ./...
```

Regenerate `results/` from the cached vectors:

```bash
go run ./cmd/registry-eval -offline
```

Search, with explanations:

```bash
go run ./cmd/registry-search search -q "autoscale pods on CPU usage" -k 5
```

Build a context within a budget:

```bash
go run ./cmd/registry-search context -q "expose a deployment through a service" -budget 800
```

Serve `GET /search` and `POST /context`:

```bash
go run ./cmd/registry-search serve -addr :8080
```

Re-embed with a live Ollama, here the official Docker image:

```bash
docker run -d -p 11434:11434 ollama/ollama:0.11.4 && docker exec <container> ollama pull all-minilm
```

## Open questions for maintainers

- **Where the index lives.** In-process, SQLite (next to the registry tables), or pgvector? And should records be keyed by the natural key, as here, or by the database UUID?
- **What "latest" means.** Should it follow the seeder (currently a Kubernetes pre-release, meshkit #1139) or proper semver order?
- **Token budget unit.** meshery/meshery#19645 asks the same question. Which evaluation harness should these numbers plug into?
- **Index hooks.** `SeedComponents`, `RegisterMeshmodels` and `DeleteModel` have no hook an index could follow; that is the first upstream change an integration needs.

## Limitations

- **Small evaluation.** 48 judged queries, graded once by one person; the intervals are wide.
- **Small corpus.** One version per model (except in the staleness tests), and a 7-model subset of Meshery's 479.
- **Estimated tokens.** Token counts are $\lceil\text{chars}/4\rceil + 8$, not a model tokenizer.
- **Not integrated or proposed.** This is a standalone module, not wired into Meshery's server, and nothing has been posted upstream yet.

## Layout

```
internal/registry/   read model directories → records with stable keys and projection text
internal/index/      BM25, dense, hybrid, filters, explanations; upsert/delete/reconcile
internal/embed/      Ollama client, hashing test embedder, vector cache
internal/packer/     context under a token budget
internal/eval/       graded queries, Recall/MRR/nDCG, bootstrap, error taxonomy
cmd/registry-search/ CLI and HTTP service
cmd/registry-eval/   evaluation → results/
eval/                queries.json, cached embeddings
results/             report.md, per_query.csv, metrics.json, latency.md, context-example.json
docs/                design.md, evaluation.md
```
