// Command registry-search indexes the corpus and answers searches and context
// requests, from the command line or over HTTP.
//
//	registry-search search  -q "autoscale pods on CPU" [-method hybrid] [-model kubernetes] [-k 10]
//	registry-search context -q "expose a deployment" -budget 800
//	registry-search serve   -addr :8080     # GET /search?q=&method=&model=&type=&apiVersion=&includeModels=&k=, POST /context
//
// Dense and hybrid search use an embedding model through the vector cache in
// eval/embeddings: a local Ollama model (-embedder all-minilm, the default
// backend), or any OpenAI-compatible endpoint, hosted or local:
//
//	EMBEDDING_API_KEY=... registry-search search -backend openai \
//	    -embed-url https://api.openai.com/v1 -embedder text-embedding-3-small -q "..."
//
// -embedder none gives BM25 only.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/embed"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/index"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/packer"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/registry"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: registry-search search|context|serve [flags]")
		os.Exit(2)
	}
	cmd := os.Args[1]
	fs := flag.NewFlagSet(cmd, flag.ExitOnError)
	root := fs.String("corpus-root", ".upstream/meshery", "meshery checkout with models/")
	corpus := fs.String("corpus", "corpus.txt", "model@version list")
	embedder := fs.String("embedder", "all-minilm", "embedding model (vectors cached in eval/embeddings), or none")
	var eo embedOptions
	fs.StringVar(&eo.backend, "backend", "ollama", "embedding backend: ollama | openai (any OpenAI-compatible /embeddings endpoint)")
	fs.StringVar(&eo.ollama, "ollama", "http://localhost:11434", "Ollama URL")
	fs.StringVar(&eo.url, "embed-url", "https://api.openai.com/v1", "base URL of the OpenAI-compatible endpoint; the key is read from EMBEDDING_API_KEY")
	fs.StringVar(&eo.revision, "embed-revision", "", "label for the hosted model's weights, part of the cache identity")
	fs.IntVar(&eo.dimensions, "embed-dimensions", 0, "ask the hosted model for vectors of this length (0: its default)")
	q := fs.String("q", "", "query or intent")
	method := fs.String("method", "hybrid", "substring | bm25 | dense | hybrid")
	k := fs.Int("k", 10, "results")
	budget := fs.Int("budget", 800, "context budget in estimated tokens")
	addr := fs.String("addr", ":8080", "listen address for serve")
	var f index.Filter
	fs.StringVar(&f.Type, "type", "", "component | relationship")
	fs.StringVar(&f.Model, "model", "", "model name")
	fs.StringVar(&f.ModelVersion, "model-version", "", "model version")
	fs.StringVar(&f.APIVersion, "api-version", "", "component apiVersion")
	fs.BoolVar(&f.IncludeLists, "include-lists", false, "include *List kinds")
	fs.BoolVar(&f.IncludeModels, "include-models", false, "include model records (or use -type model)")
	fs.Parse(os.Args[2:])

	ctx := context.Background()
	list, err := registry.ReadCorpusList(*corpus)
	check(err)
	recs, err := registry.LoadCorpus(*root, list)
	check(err)
	ix := index.New(newEmbedder(ctx, *embedder, eo))
	_, err = ix.Upsert(ctx, recs...)
	check(err)

	switch cmd {
	case "search":
		hits, err := ix.Search(ctx, *q, index.Method(*method), f, *k)
		check(err)
		for _, h := range hits {
			e, _ := json.Marshal(h.Explanation)
			fmt.Printf("%2d  %.4f  %s\n    %s\n", h.Rank, h.Score, h.Key, e)
		}
	case "context":
		c, err := packer.Pack(ctx, ix, recs, *q, *budget, f)
		check(err)
		check(printJSON(os.Stdout, c))
	case "serve":
		http.HandleFunc("GET /search", func(w http.ResponseWriter, r *http.Request) {
			v := r.URL.Query()
			filter := index.Filter{Type: v.Get("type"), Model: v.Get("model"), ModelVersion: v.Get("modelVersion"),
				APIVersion: v.Get("apiVersion"), IncludeLists: v.Get("includeLists") == "true",
				IncludeModels: v.Get("includeModels") == "true"}
			m := index.Method(v.Get("method"))
			if m == "" {
				m = index.Hybrid
			}
			limit, _ := strconv.Atoi(v.Get("k"))
			hits, err := ix.Search(r.Context(), v.Get("q"), m, filter, limit)
			if err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			respond(w, r, map[string]any{"total_count": len(hits), "results": hits})
		})
		http.HandleFunc("POST /context", func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Intent  string       `json:"intent"`
				Budget  int          `json:"budget"`
				Filters index.Filter `json:"filters"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Intent == "" || req.Budget <= 0 {
				http.Error(w, "want {intent, budget > 0, filters}", http.StatusBadRequest)
				return
			}
			c, err := packer.Pack(r.Context(), ix, recs, req.Intent, req.Budget, req.Filters)
			if err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			respond(w, r, c)
		})
		log.Printf("%d records indexed; listening on %s", ix.Len(), *addr)
		check(http.ListenAndServe(*addr, nil))
	default:
		log.Fatalf("unknown command %q", cmd)
	}
}

type embedOptions struct {
	backend, ollama, url, revision string
	dimensions                     int
}

// newEmbedder returns the chosen embedder behind the vector cache. For Ollama
// it falls back to the cache alone when Ollama is not reachable (queries
// outside the cache then fail).
func newEmbedder(ctx context.Context, model string, o embedOptions) index.Embedder {
	if model == "none" {
		return nil
	}
	path := filepath.Join("eval", "embeddings", strings.ReplaceAll(model, "/", "_")+".json.gz")
	switch o.backend {
	case "openai":
		e := &embed.OpenAI{URL: strings.TrimSuffix(o.url, "/"), Model: model, APIKey: os.Getenv("EMBEDDING_API_KEY"),
			Revision: o.revision, Dimensions: o.dimensions}
		c, err := embed.NewCached(e, e.ID(), path)
		check(err)
		return c
	case "ollama":
	default:
		log.Fatalf("unknown -backend %q (ollama | openai)", o.backend)
	}
	if digest, err := embed.OllamaDigest(ctx, o.ollama, model); err == nil {
		e := &embed.Ollama{URL: o.ollama, Model: model, Digest: digest}
		if model == "nomic-embed-text" {
			e.DocPrefix, e.QueryPrefix = "search_document: ", "search_query: "
		}
		c, err := embed.NewCached(e, e.ID(), path)
		check(err)
		return c
	}
	raw, err := os.ReadFile(filepath.Join("eval", "embeddings", model+".id"))
	check(err)
	c, err := embed.NewCached(nil, string(raw[:len(raw)-1]), path)
	check(err)
	log.Printf("Ollama not reachable: using cached %s vectors only", model)
	return c
}

func printJSON(w interface{ Write([]byte) (int, error) }, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

// respond writes v as the response. A failed write (the client went away) ends
// only this request; the status line has already been sent, so it is logged.
func respond(w http.ResponseWriter, r *http.Request, v any) {
	w.Header().Set("Content-Type", "application/json")
	if err := printJSON(w, v); err != nil {
		log.Printf("%s %s: writing response: %v", r.Method, r.URL.Path, err)
	}
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
