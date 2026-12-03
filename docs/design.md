# Design

References are to [meshery/meshery](https://github.com/meshery/meshery) at [`e7d948c`](https://github.com/meshery/meshery/tree/e7d948c7e166ad6d9fe4ac4514a30619b431d54d) and [meshery/meshkit](https://github.com/meshery/meshkit) v1.0.29.

## 1. What Meshery offers today

```mermaid
flowchart LR
  F["models/{model}/{version}/v1.0.0/<br/>model.json · components/*.json · relationships/*.json"]
  F -- "seed: newest version per model" --> R[RegistryManager]
  R --> D[(SQLite, rebuilt on every start)]
  D --> H["GET /api/registry/components?search=q<br/>display_name LIKE %q%"]
  D --> E["POST /api/registry/relationships/evaluate<br/>policy engine: is a design valid?"]
```

**Search today:**

- **How it matches.** `GET /api/registry/components?search=q` sets `Greedy` and `DisplayName = q` (`server/handlers/component_handler.go:741-743`). meshkit then filters `display_name LIKE %q%` and orders by display name, with no relevance score (`component_filter.go:88,129`).
- **What it cannot find.**
  - Display names contain spaces ("Horizontal Pod Autoscaler"), so the kind name `HorizontalPodAutoscaler` matches nothing.
  - Descriptions and schemas are never searched, so an intent such as "autoscale pods on CPU" matches nothing either.
- **Relationships.** The relationship listing ignores `search` (`relationship_handlers.go:64`), so relationships cannot be searched by the kinds they connect.
- **Unstable identifiers.** Component and relationship IDs are new random UUIDs on every registration, so they cannot key an index.

## 2. Records and stable keys

`internal/registry` reads the model directories listed in [`corpus.txt`](../corpus.txt). It uses stable releases, not the seeder's "latest", which for Kubernetes is a pre-release (meshkit #1139). Each model, component and relationship becomes a `Record` with a key derived from its content:

| Entity | Key |
|---|---|
| model | `model:{name}@{version}` |
| component | `component:{model}@{modelVersion}/{kind}@{apiVersion}`, the same natural key Meshery deduplicates on |
| relationship | `relationship:{model}@{modelVersion}/{kind}.{type}.{subType}/{sha256(canonical selectors)[:12]}` |

The model version is part of the key. Moving Kubernetes from v1.36.1 to v1.37.1 is therefore a delete of every v1.36.1 record and an add of every v1.37.1 record, never an in-place update that could leave old text behind.

A relationship's type is read from the JSON content, never from the file name. Some files named `edge-binding-*` declare `non-binding`; a test checks this. Each endpoint is recorded as `model/Kind` from its selector, because selectors cross models: a `kube-prometheus-stack` relationship points at `kubernetes/ServiceAccount`.

`model.json` has no description, so a model record's text is its names, version, category and the kinds it defines. Model records are excluded from rankings unless a request asks for them (`type=model` or `includeModels`).

**Projection `p1`** (the text that is ranked):

| Entity | Text |
|---|---|
| component | `{Kind} {apiVersion} ({Kind split into words}). Model {model} {version}. Category …` · `schema.description`, first 3 sentences · spec fields two levels deep, each with its first sentence, looking through `allOf` |
| relationship | `{kind}/{type}/{subType} relationship in {model} {version}: allows A → B (patches x → y); …` · description |

Every record also has a one-line compact form, used when the context budget is tight. The top-level `description` is empty for every Kubernetes component, which is why the text is built from the schema.

## 3. Ranking

All methods apply the same hard filters *before* ranking:

- entity type, model, model version and apiVersion;
- `*List` kinds excluded unless requested (73 of the 158 Kubernetes components are List kinds).

Ties are broken by key, so rankings are deterministic.

**Substring.** This is Meshery today: components whose display name contains the query, case-insensitive, ordered by display name. It is the baseline.

**BM25.** With $k_1 = 1.2$ and $b = 0.75$:

$$
\text{BM25}(D,Q)=\sum_{q\in Q}\text{IDF}(q)\,\frac{f(q,D)\,(k_1+1)}{f(q,D)+k_1\left(1-b+b\,\frac{|D|}{\text{avgdl}}\right)},
\qquad
\text{IDF}(q)=\ln\!\left(1+\frac{N-n_q+0.5}{n_q+0.5}\right)
$$

- **Tokens.** Text is lowercased and split on non-alphanumerics and camelCase. A camelCase word is kept whole as well as split, so `HorizontalPodAutoscaler` yields `horizontalpodautoscaler horizontal pod autoscaler`. Stopwords are dropped and a plural `s` is stripped.
- **Kind weighting.** A component's kind terms are repeated 3× in its document, a simple field weight.
- **Statistics.** $N$, $n_q$ and avgdl cover the whole index, so a filter changes which records are returned, not their scores.

**Dense.** Each record's text is embedded and L2-normalised, and scored as $\cos(\mathbf q, \mathbf d) = \mathbf q \cdot \mathbf d$ by exact search over about 300 vectors.

- **Models.** Two Ollama models are evaluated: `all-minilm` (384 dimensions) and `nomic-embed-text` (768 dimensions, with its `search_document:` and `search_query:` prefixes).
- **Backends.** An `Embedder` turns texts into vectors and names itself with an ID. Two implement it. `Ollama` calls a local server's `/api/embed`; its ID includes the model digest. `OpenAI` calls any OpenAI-compatible `POST /embeddings`, the shape hosted services and local servers such as vLLM share. Its ID is the host, the model, an optional weights label (`-embed-revision`) and any requested dimension, since a hosted model's name need not change when its weights do. It sends the key from `EMBEDDING_API_KEY` as a bearer token, orders results by their `index`, and retries HTTP 429 and 5xx up to 3 times, honouring `Retry-After` up to 60 s.
- **Cached vectors.** The vectors are cached in `eval/embeddings`, keyed by $\text{sha256}(\text{embedder ID} \Vert \text{role} \Vert \text{text})$, so the evaluation is reproducible without the model. The embedder ID identifies the weights, so vectors from other weights are never reused.

**Hybrid.** Reciprocal rank fusion of the BM25 and dense rankings:

$$
\text{RRF}(d)=\sum_{r\in\{\text{bm25},\,\text{dense}\}}\frac{1}{60+\text{rank}_r(d)}
$$

**Explanations.** Every hit carries the BM25 contribution of each query term, the cosine score, its rank in each list, the RRF score and the filters applied. For example:

```
1  0.0328  component:kubernetes@v1.37.1/HorizontalPodAutoscaler@autoscaling/v1
   {"bm25":10.43,"termScore":{"cpu":7.84,"pod":2.59},"cosine":0.726,"bm25Rank":1,"denseRank":1,"rrf":0.0328,"filters":["exclude *List kinds"]}
```

## 4. Context under a budget

`internal/packer` assembles context for an intent within a budget of $B$ estimated tokens. A text counts as $\lceil\text{bytes}/4\rceil + 8$ tokens; whether Meshery should use a model tokenizer instead is the open question of meshery/meshery#19645.

```mermaid
flowchart TD
  I[intent, budget B, filters] --> H["hybrid top 20"]
  H --> G{"next hit by score"}
  G -->|full form fits| F[pack full]
  G -->|only compact fits| C[pack compact, truncated]
  G -->|neither| X[drop]
  F & C --> K{"a registered relationship the filters admit<br/>now names two packed model/Kind endpoints?"}
  K -->|yes| R[pack that relationship next]
  K -->|no| G
  R --> G
```

- **Relationships come only from the registry,** never from similarity. A relationship is added once its allow selectors name at least two packed components by model and kind, with at least one on each side, and only if the request's type, model and model-version filters admit it. Endpoint identity is all that is matched; the selectors' match conditions are left to the policy engine. It is packed ahead of weaker records: in the example, the registered `Deployment → HorizontalPodAutoscaler` relationship follows HPA and Deployment directly ([results/context-example.json](../results/context-example.json)). A relationship that ranks above its endpoints is packed as a search hit and is not added again when they arrive.
- **Budget accounting.** Each entry's cost is the estimate applied to the entry as serialized: key, form, score and text. Other response fields (filters, dropped keys) are not counted, and the estimate is not a model tokenizer, so `tokensUsed ≤ B` holds for the estimate only.
- **The output** reports `tokensUsed ≤ B`, `truncated`, the dropped keys, and `validity: "not-validated"` with `validateWith: POST /api/registry/relationships/evaluate`. Retrieval selects candidates; Meshery's policy engine decides whether a design is valid.

## 5. Keeping the index consistent

For each record, the content hash is

$$
h=\text{sha256}(\text{projection} \Vert \text{embedder ID} \Vert \text{JSON}(\text{record})),
$$

covering every field of the parsed `Record` (not every field of the original Meshery JSON definition), so a change that only affects one search path (such as a display name, which only substring search reads) still replaces the record.

| Operation | Effect |
|---|---|
| `Upsert(r)` | no-op if $h$ is unchanged, so the record is not re-embedded; otherwise removes the old postings (updating $N$, $n_q$ and avgdl) and the old vector, then inserts the new ones |
| `Delete(key)` | removes postings, vector and record |
| `Reconcile(records)` | adds new keys, upserts changed ones, deletes keys no longer present; returns the diff |

**Concurrency.** Writes are serialised: `Upsert`, `Delete` and `Reconcile` hold a write mutex for their whole duration, including embedding. The data lock is held for writing only while the embedded change is applied, so searches continue during embedding and see the index before or after a write. A `Reconcile` applies its deletions and upserts under one lock, and on an embedding error changes nothing.

**Vector dimensions.** Every indexed vector has the dimension of the first one. A document vector of another dimension rejects the whole write, and a query vector of another dimension is an error.

**How these are tested:**

| Test | Checks |
|---|---|
| `TestIncrementalEqualsRebuild` | 50 random sequences of 40 upserts and deletes score every query the same as a fresh build of the final records, to within $10^{-9}$, for BM25, dense and hybrid |
| `TestReconcileDropsStaleVersions` | index Kubernetes v1.36.1, then reconcile to v1.37.1. ClusterTrustBundle, DeviceTaintRule, PodCertificateRequest, PodGroup, StorageVersionMigration and Workload changed apiVersion; afterwards BM25, dense and hybrid return only the new version. Removing cert-manager leaves no trace of it. |
| `TestUpsertSkipsUnchangedRecords` | unchanged records are not re-embedded; changed text no longer matches its old terms |
| `TestConcurrentReconcilesAreSerialised` | two reconciles, each to a different one-record snapshot, never embed at the same time, and the index ends with one record |
| `TestMismatchedVectorDimensionsAreErrors` | a query or document vector of the wrong dimension is an error, and a rejected write leaves the index unchanged |

## 6. How it would fit into Meshery

- **Server.** `GET /search` keeps the pagination shape of `/api/registry/components` and adds `score` and `explanation`. `POST /context` serves budgeted context. `cmd/registry-search serve` implements both over this index.
- **Index updates.** The index updates after `SeedComponents`, `RegisterMeshmodels` and `DeleteModel`, with a `Reconcile` at startup. None of these offers a hook today, which is the first upstream change needed.
- **MCP.** An MCP tool `get_registry_context` in meshery-mcp-server would call `/context`.
