package embed

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"reflect"
	"testing"
)

var ctx = context.Background()

func TestHashingIsDeterministic(t *testing.T) {
	h := Hashing{Dim: 16}
	a, _ := h.EmbedQuery(ctx, "Pod pod node")
	b, _ := h.EmbedDocuments(ctx, []string{"pod POD node"})
	if !reflect.DeepEqual(a, b[0]) {
		t.Error("same words, different vectors")
	}
}

func TestOllamaRequestAndPrefixes(t *testing.T) {
	var inputs [][]string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model string   `json:"model"`
			Input []string `json:"input"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		if r.URL.Path != "/api/embed" || req.Model != "nomic-embed-text" {
			http.Error(w, "bad request", 400)
			return
		}
		inputs = append(inputs, req.Input)
		out := make([][]float32, len(req.Input))
		for i := range out {
			out[i] = []float32{float32(i), 1}
		}
		json.NewEncoder(w).Encode(map[string]any{"embeddings": out})
	}))
	defer srv.Close()
	o := Ollama{URL: srv.URL, Model: "nomic-embed-text", Digest: "0a109f422b47aaaa", DocPrefix: "search_document: ", QueryPrefix: "search_query: "}
	docs := make([]string, 40)
	for i := range docs {
		docs[i] = "d"
	}
	vecs, err := o.EmbedDocuments(ctx, docs)
	if err != nil || len(vecs) != 40 {
		t.Fatalf("EmbedDocuments: %v, %d vectors", err, len(vecs))
	}
	if len(inputs) != 2 || len(inputs[0]) != 32 || inputs[0][0] != "search_document: d" {
		t.Errorf("batches %d, first %v", len(inputs), inputs[0][:1])
	}
	if _, err := o.EmbedQuery(ctx, "q"); err != nil || inputs[2][0] != "search_query: q" {
		t.Errorf("query input %v (%v)", inputs[2], err)
	}
	if o.ID() != "ollama:nomic-embed-text@0a109f422b47" {
		t.Errorf("ID = %s", o.ID())
	}
}

func TestCacheRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "c.json.gz")
	c, _ := NewCached(Hashing{Dim: 8}, "hashing-8", path)
	v1, _ := c.EmbedDocuments(ctx, []string{"alpha", "beta"})
	q1, _ := c.EmbedQuery(ctx, "alpha")
	if c.Misses != 3 {
		t.Fatalf("misses = %d", c.Misses)
	}
	if err := c.Save(path); err != nil {
		t.Fatal(err)
	}
	// Reload without a model: everything must come from the file.
	off, err := NewCached(nil, "hashing-8", path)
	if err != nil {
		t.Fatal(err)
	}
	v2, err := off.EmbedDocuments(ctx, []string{"alpha", "beta"})
	q2, err2 := off.EmbedQuery(ctx, "alpha")
	if err != nil || err2 != nil || !reflect.DeepEqual(v1, v2) || !reflect.DeepEqual(q1, q2) || off.Misses != 0 {
		t.Fatalf("offline cache differs: %v %v", err, err2)
	}
	// A document vector is never served for the same text as a query.
	if _, err := off.EmbedQuery(ctx, "beta"); err == nil {
		t.Error("query served from a document vector")
	}
	if _, err := NewCached(nil, "other-embedder", path); err == nil {
		t.Error("cache of another embedder accepted")
	}
}
