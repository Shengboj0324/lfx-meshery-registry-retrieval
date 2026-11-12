// Command registry-eval scores every ranking method on eval/queries.json and
// writes results/: report.md, per_query.csv, metrics.json, latency.md and a
// packed-context example.
//
// Dense methods use Ollama models through a vector cache in eval/embeddings.
// With -offline the cache alone is used, so the quality numbers can be
// reproduced without Ollama; latency then measures only in-process work.
package main

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/embed"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/eval"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/index"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/packer"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/registry"
)

// Embedding models, with the task prefixes nomic-embed-text was trained with.
var models = map[string][2]string{
	"all-minilm":       {"", ""},
	"nomic-embed-text": {"search_document: ", "search_query: "},
}

// modelQueries probe model records; they are reported, not scored.
var modelQueries = []string{"service mesh", "certificate management", "event-driven autoscaling", "monitoring and alerting", "policy engine"}

type run struct {
	name    string // e.g. "hybrid (nomic-embed-text)"
	method  index.Method
	ix      *index.Index
	results map[string]eval.Scores
	top     map[string][]string
}

func main() {
	root := flag.String("corpus-root", ".upstream/meshery", "meshery checkout with the models/ directory")
	corpusList := flag.String("corpus", "corpus.txt", "model@version list")
	queriesPath := flag.String("queries", "eval/queries.json", "graded queries")
	embedders := flag.String("embedders", "all-minilm,nomic-embed-text", "Ollama embedding models")
	ollamaURL := flag.String("ollama", "http://localhost:11434", "Ollama URL")
	cacheDir := flag.String("cache", "eval/embeddings", "embedding cache directory")
	outDir := flag.String("out", "results", "output directory")
	offline := flag.Bool("offline", false, "use only cached embeddings")
	reps := flag.Int("reps", 20, "repetitions per query for latency")
	flag.Parse()
	ctx := context.Background()

	list, err := registry.ReadCorpusList(*corpusList)
	check(err)
	recs, err := registry.LoadCorpus(*root, list)
	check(err)
	byKey := map[string]registry.Record{}
	for _, r := range recs {
		byKey[r.Key] = r
	}
	queries, err := eval.LoadQueries(*queriesPath, recs)
	check(err)
	check(os.MkdirAll(*outDir, 0o755))
	check(os.MkdirAll(*cacheDir, 0o755))

	lex := index.New(nil)
	start := time.Now()
	_, err = lex.Upsert(ctx, recs...)
	check(err)
	lexBuild := time.Since(start)
	runs := []*run{{name: "substring (Meshery today)", method: index.Substring, ix: lex}, {name: "bm25", method: index.BM25, ix: lex}}

	var latency strings.Builder
	fmt.Fprintf(&latency, "| Embedder | Index build (ms/record) | Query embedding p50 / p95 / p99 (ms) |\n|---|---|---|\n")
	fmt.Fprintf(&latency, "| none (BM25 only) | %.3f | — |\n", ms(lexBuild)/float64(len(recs)))
	var caches []*embed.Cached
	for _, name := range strings.Split(*embedders, ",") {
		prefixes := models[name]
		var inner *embed.Ollama
		id := ""
		if !*offline {
			digest, err := embed.OllamaDigest(ctx, *ollamaURL, name)
			check(err)
			inner = &embed.Ollama{URL: *ollamaURL, Model: name, Digest: digest, DocPrefix: prefixes[0], QueryPrefix: prefixes[1]}
			id = inner.ID()
		} else {
			id = cachedID(*cacheDir, name)
		}
		path := filepath.Join(*cacheDir, name+".json.gz")
		var c *embed.Cached
		if inner != nil {
			c, err = embed.NewCached(inner, id, path)
		} else {
			c, err = embed.NewCached(nil, id, path)
		}
		check(err)
		caches = append(caches, c)
		ix := index.New(c)
		start := time.Now()
		_, err = ix.Upsert(ctx, recs...)
		check(err)
		build := time.Since(start)

		// Live query-embedding latency; the evaluation itself reads vectors from the cache.
		embedCell := "— (offline)"
		if inner != nil {
			var times []float64
			for _, q := range queries {
				t0 := time.Now()
				_, err := inner.EmbedQuery(ctx, q.Text)
				check(err)
				times = append(times, ms(time.Since(t0)))
			}
			embedCell = fmt.Sprintf("%.1f / %.1f / %.1f", eval.Percentile(times, 50), eval.Percentile(times, 95), eval.Percentile(times, 99))
		}
		buildCell := "cached"
		if c.Misses > 0 {
			buildCell = fmt.Sprintf("%.2f (%d embedded)", ms(build)/float64(len(recs)), c.Misses)
		}
		fmt.Fprintf(&latency, "| %s | %s | %s |\n", id, buildCell, embedCell)
		runs = append(runs, &run{name: "dense (" + name + ")", method: index.Dense, ix: ix},
			&run{name: "hybrid (" + name + ")", method: index.Hybrid, ix: ix})
	}

	// Rank every query with every method.
	f := index.Filter{}
	for _, r := range runs {
		r.results, r.top = map[string]eval.Scores{}, map[string][]string{}
		for _, q := range queries {
			hits, err := r.ix.Search(ctx, q.Text, r.method, f, 10)
			check(err)
			r.top[q.ID] = eval.Keys(hits)
			r.results[q.ID] = eval.Score(r.top[q.ID], q.Relevant)
		}
	}

	// Retrieval latency: Search only, query vectors already cached.
	fmt.Fprintf(&latency, "\n| Method | Search p50 / p95 / p99 (µs) |\n|---|---|\n")
	for _, r := range runs {
		var times []float64
		for i := 0; i < *reps; i++ {
			for _, q := range queries {
				t0 := time.Now()
				_, err := r.ix.Search(ctx, q.Text, r.method, f, 10)
				check(err)
				times = append(times, float64(time.Since(t0).Nanoseconds())/1e3)
			}
		}
		fmt.Fprintf(&latency, "| %s | %.0f / %.0f / %.0f |\n", r.name, eval.Percentile(times, 50), eval.Percentile(times, 95), eval.Percentile(times, 99))
	}
	// Context packing uses the best hybrid configuration of the evaluation above.
	packRun := runs[len(runs)-1]
	for _, r := range runs {
		if r.name == "hybrid (all-minilm)" {
			packRun = r
		}
	}
	packIx := packRun.ix
	var packTimes []float64
	for i := 0; i < *reps; i++ {
		for _, q := range queries {
			t0 := time.Now()
			_, err := packer.Pack(ctx, packIx, recs, q.Text, 1000, f)
			check(err)
			packTimes = append(packTimes, float64(time.Since(t0).Nanoseconds())/1e3)
		}
	}
	fmt.Fprintf(&latency, "| context packing, budget 1000 (%s) | %.0f / %.0f / %.0f |\n", packRun.name,
		eval.Percentile(packTimes, 50), eval.Percentile(packTimes, 95), eval.Percentile(packTimes, 99))

	writeReport(*outDir, queries, runs, byKey, recs)
	writePerQuery(*outDir, queries, runs, byKey)
	check(os.WriteFile(filepath.Join(*outDir, "latency.md"), []byte(latency.String()), 0o644))

	example, err := packer.Pack(ctx, packIx, recs, "autoscale a deployment on CPU usage", 400, f)
	check(err)
	writeJSON(filepath.Join(*outDir, "context-example.json"), example)

	for i, name := range strings.Split(*embedders, ",") {
		if !*offline {
			check(caches[i].Save(filepath.Join(*cacheDir, name+".json.gz")))
			check(os.WriteFile(filepath.Join(*cacheDir, name+".id"), []byte(caches[i].ID()+"\n"), 0o644))
		}
	}
	log.Printf("wrote %s", *outDir)
}

func writeReport(dir string, queries []eval.Query, runs []*run, byKey map[string]registry.Record, recs []registry.Record) {
	var b strings.Builder
	judged := 0
	for _, q := range queries {
		if len(q.Relevant) > 0 {
			judged++
		}
	}
	nList, nModel := 0, 0
	for _, r := range recs {
		if r.IsList {
			nList++
		}
		if r.Type == registry.Model {
			nModel++
		}
	}
	fmt.Fprintf(&b, "# Retrieval evaluation\n\nGenerated by `go run ./cmd/registry-eval`. Corpus: %d records, of which the default filter excludes %d *List kinds and %d model records. "+
		"Queries: %d, of which %d have judged relevant records and %d have none.\n\n", len(recs), nList, nModel, len(queries), judged, len(queries)-judged)

	fmt.Fprintf(&b, "## Quality (mean over the %d judged queries)\n\n| Method | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs BM25 [95%% CI] |\n|---|---|---|---|---|---|\n", judged)
	bm25 := runs[1]
	for _, r := range runs {
		var r5, r10, rr, nd []float64
		var base []float64
		for _, q := range queries {
			if len(q.Relevant) == 0 {
				continue
			}
			s := r.results[q.ID]
			r5, r10, rr, nd = append(r5, s.Recall5), append(r10, s.Recall10), append(rr, s.RR), append(nd, s.NDCG10)
			base = append(base, bm25.results[q.ID].NDCG10)
		}
		delta := "—"
		if r != bm25 {
			m, lo, hi := eval.PairedBootstrap(base, nd, 10000, 1)
			delta = fmt.Sprintf("%+.3f [%+.3f, %+.3f]", m, lo, hi)
		}
		fmt.Fprintf(&b, "| %s | %.3f | %.3f | %.3f | %.3f | %s |\n", r.name, mean(r5), mean(r10), mean(rr), mean(nd), delta)
	}

	classes := []string{"exact", "paraphrase", "ambiguous", "version", "relationship"}
	fmt.Fprintf(&b, "\n## nDCG@10 by query class\n\n| Method |")
	for _, c := range classes {
		n := 0
		for _, q := range queries {
			if q.Class == c {
				n++
			}
		}
		fmt.Fprintf(&b, " %s (%d) |", c, n)
	}
	fmt.Fprintf(&b, "\n|---|%s\n", strings.Repeat("---|", len(classes)))
	for _, r := range runs {
		fmt.Fprintf(&b, "| %s |", r.name)
		for _, c := range classes {
			var xs []float64
			for _, q := range queries {
				if q.Class == c {
					xs = append(xs, r.results[q.ID].NDCG10)
				}
			}
			fmt.Fprintf(&b, " %.3f |", mean(xs))
		}
		b.WriteString("\n")
	}

	cats := []string{eval.TopicalDrift, eval.OtherType, eval.CrossModel, eval.VersionMisfit, eval.WrongDirection}
	fmt.Fprintf(&b, "\n## Wrong first answers\n\nJudged queries whose top hit is graded 0, by cause.\n\n| Method | %s | total of %d |\n|---|%s---|\n",
		strings.Join(cats, " | "), judged, strings.Repeat("---|", len(cats)))
	for _, r := range runs {
		counts := map[string]int{}
		total := 0
		for _, q := range queries {
			if len(q.Relevant) == 0 || len(r.top[q.ID]) == 0 {
				continue
			}
			if key := r.top[q.ID][0]; q.Relevant[key] == 0 {
				counts[eval.Classify(q, byKey[key], byKey)]++
				total++
			}
		}
		fmt.Fprintf(&b, "| %s |", r.name)
		for _, c := range cats {
			fmt.Fprintf(&b, " %d |", counts[c])
		}
		fmt.Fprintf(&b, " %d |\n", total)
	}
	fmt.Fprintf(&b, "\nSubstring returns nothing for most queries, so it has few wrong first answers but almost no right ones.\n")

	fmt.Fprintf(&b, "\n## Queries with no answer: the top hit is still returned\n\nNo method knows that nothing matches; similarity is not validity.\n\n| Query |")
	for _, r := range runs {
		fmt.Fprintf(&b, " %s |", r.name)
	}
	fmt.Fprintf(&b, "\n|---|%s\n", strings.Repeat("---|", len(runs)))
	for _, q := range queries {
		if len(q.Relevant) > 0 {
			continue
		}
		fmt.Fprintf(&b, "| %s |", q.Text)
		for _, r := range runs {
			top := "(none)"
			if len(r.top[q.ID]) > 0 {
				top = shortKey(r.top[q.ID][0])
			}
			fmt.Fprintf(&b, " %s |", top)
		}
		b.WriteString("\n")
	}
	fmt.Fprintf(&b, "\n## Model lookup (type=model filter, not scored)\n\nModel records are excluded from the rankings above by default; with `type=model` they answer which model covers a topic. Top hit per method:\n\n| Query |")
	modelRuns := runs[1:] // substring searches component display names only
	for _, r := range modelRuns {
		fmt.Fprintf(&b, " %s |", r.name)
	}
	fmt.Fprintf(&b, "\n|---|%s\n", strings.Repeat("---|", len(modelRuns)))
	for _, q := range modelQueries {
		fmt.Fprintf(&b, "| %s |", q)
		for _, r := range modelRuns {
			hits, err := r.ix.Search(context.Background(), q, r.method, index.Filter{Type: registry.Model}, 1)
			check(err)
			top := "(none)"
			if len(hits) > 0 {
				top = strings.TrimPrefix(hits[0].Key, "model:")
			}
			fmt.Fprintf(&b, " %s |", top)
		}
		b.WriteString("\n")
	}
	check(os.WriteFile(filepath.Join(dir, "report.md"), []byte(b.String()), 0o644))

	summary := map[string]map[string]float64{}
	for _, r := range runs {
		var nd, rr []float64
		for _, q := range queries {
			if len(q.Relevant) > 0 {
				nd, rr = append(nd, r.results[q.ID].NDCG10), append(rr, r.results[q.ID].RR)
			}
		}
		summary[r.name] = map[string]float64{"ndcg10": round3(mean(nd)), "mrr": round3(mean(rr))}
	}
	writeJSON(filepath.Join(dir, "metrics.json"), summary)
}

func writePerQuery(dir string, queries []eval.Query, runs []*run, byKey map[string]registry.Record) {
	fh, err := os.Create(filepath.Join(dir, "per_query.csv"))
	check(err)
	defer fh.Close()
	w := csv.NewWriter(fh)
	header := []string{"id", "class", "query"}
	for _, r := range runs {
		header = append(header, r.name+" nDCG@10", r.name+" first valid rank", r.name+" top 1")
	}
	check(w.Write(header))
	for _, q := range queries {
		row := []string{q.ID, q.Class, q.Text}
		for _, r := range runs {
			s := r.results[q.ID]
			top := ""
			if len(r.top[q.ID]) > 0 {
				top = shortKey(r.top[q.ID][0])
			}
			row = append(row, fmt.Sprintf("%.3f", s.NDCG10), fmt.Sprint(s.FirstValidRank), top)
		}
		check(w.Write(row))
	}
	w.Flush()
	check(w.Error())
}

// shortKey drops the model version: component:kubernetes@v1.37.1/Pod@v1 → kubernetes/Pod@v1.
func shortKey(key string) string {
	typ, rest, _ := strings.Cut(key, ":")
	model, tail, _ := strings.Cut(rest, "@")
	_, path, _ := strings.Cut(tail, "/")
	if typ == registry.Relationship {
		return "rel " + model + "/" + path
	}
	return model + "/" + path
}

func cachedID(dir, name string) string {
	raw, err := os.ReadFile(filepath.Join(dir, name+".id"))
	check(err)
	return strings.TrimSpace(string(raw))
}

func writeJSON(path string, v any) {
	raw, err := json.MarshalIndent(v, "", "  ")
	check(err)
	check(os.WriteFile(path, append(raw, '\n'), 0o644))
}

func mean(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	var s float64
	for _, x := range xs {
		s += x
	}
	return s / float64(len(xs))
}

func round3(x float64) float64 { return float64(int(x*1000+0.5)) / 1000 }

func ms(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e6 }

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
