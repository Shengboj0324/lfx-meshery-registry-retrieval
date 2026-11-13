package index

import (
	"context"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/embed"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/registry"
)

const corpusRoot = "../../.upstream/meshery"

var ctx = context.Background()

func rec(key, kind, text string) registry.Record {
	return registry.Record{Key: key, Type: registry.Relationship, Model: "m", ModelVersion: "1", Kind: kind, Text: text}
}

func TestTokenize(t *testing.T) {
	got := Tokenize("HorizontalPodAutoscaler scales the Pods; ingress status")
	want := []string{"horizontalpodautoscaler", "horizontal", "pod", "autoscaler", "scale", "pod", "ingress", "status"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("Tokenize = %v, want %v", got, want)
	}
}

// BM25 on three documents, checked against the formula by hand.
func TestBM25MatchesFormula(t *testing.T) {
	ix := New(nil)
	if _, err := ix.Upsert(ctx, rec("a", "x", "pod pod node"), rec("b", "x", "pod"), rec("c", "x", "node disk disk disk")); err != nil {
		t.Fatal(err)
	}
	hits, _ := ix.Search(ctx, "pod", BM25, Filter{}, 0)
	// N=3, n_pod=2, avgdl=(3+1+4)/3; IDF = ln(1 + (3-2+0.5)/(2+0.5)).
	idf := math.Log(1 + 1.5/2.5)
	avgdl := 8.0 / 3
	score := func(tf, dl float64) float64 { return idf * tf * (K1 + 1) / (tf + K1*(1-B+B*dl/avgdl)) }
	want := map[string]float64{"a": score(2, 3), "b": score(1, 1)}
	if len(hits) != 2 {
		t.Fatalf("hits = %v", hits)
	}
	for _, h := range hits {
		if math.Abs(h.Score-want[h.Key]) > 1e-12 {
			t.Errorf("%s: score %v, want %v", h.Key, h.Score, want[h.Key])
		}
		if math.Abs(h.Explanation.TermScore["pod"]-h.Score) > 1e-12 || h.Explanation.BM25Rank != h.Rank {
			t.Errorf("%s: explanation %+v does not account for the score", h.Key, h.Explanation)
		}
	}
	// Length normalisation lets the one-word document b outrank a despite a's tf of 2.
	if want["b"] <= want["a"] || hits[0].Key != "b" {
		t.Errorf("order %s, %s for scores a=%v b=%v", hits[0].Key, hits[1].Key, want["a"], want["b"])
	}
}

func TestFiltersAndListKinds(t *testing.T) {
	a := registry.Record{Key: "component:k@1/Pod@v1", Type: registry.Component, Model: "k", ModelVersion: "1", Kind: "Pod", APIVersion: "v1", Text: "pod"}
	l := registry.Record{Key: "component:k@1/PodList@v1", Type: registry.Component, Model: "k", ModelVersion: "1", Kind: "PodList", APIVersion: "v1", IsList: true, Text: "pod list"}
	o := registry.Record{Key: "component:o@2/Pod@v2", Type: registry.Component, Model: "o", ModelVersion: "2", Kind: "Pod", APIVersion: "v2", Text: "pod"}
	ix := New(nil)
	ix.Upsert(ctx, a, l, o)
	keys := func(f Filter) []string {
		hits, _ := ix.Search(ctx, "pod", BM25, f, 0)
		var out []string
		for _, h := range hits {
			out = append(out, h.Key)
		}
		sort.Strings(out)
		return out
	}
	if got := keys(Filter{}); !reflect.DeepEqual(got, []string{a.Key, o.Key}) {
		t.Errorf("default filter (no lists) = %v", got)
	}
	if got := keys(Filter{IncludeLists: true}); len(got) != 3 {
		t.Errorf("IncludeLists = %v", got)
	}
	if got := keys(Filter{Model: "o"}); !reflect.DeepEqual(got, []string{o.Key}) {
		t.Errorf("model filter = %v", got)
	}
	if got := keys(Filter{APIVersion: "v1", IncludeLists: true}); len(got) != 2 {
		t.Errorf("apiVersion filter = %v", got)
	}
}

func TestTiesBreakByKey(t *testing.T) {
	ix := New(embed.Hashing{Dim: 64})
	ix.Upsert(ctx, rec("z", "x", "same text"), rec("a", "x", "same text"), rec("m", "x", "same text"))
	for _, m := range []Method{BM25, Dense, Hybrid} {
		hits, err := ix.Search(ctx, "same text", m, Filter{}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if hits[0].Key != "a" || hits[1].Key != "m" || hits[2].Key != "z" {
			t.Errorf("%s: order %s %s %s", m, hits[0].Key, hits[1].Key, hits[2].Key)
		}
	}
}

type countingEmbedder struct {
	embed.Hashing
	docs int
}

func (c *countingEmbedder) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	c.docs += len(texts)
	return c.Hashing.EmbedDocuments(ctx, texts)
}

func TestUpsertSkipsUnchangedRecords(t *testing.T) {
	e := &countingEmbedder{Hashing: embed.Hashing{Dim: 32}}
	ix := New(e)
	r1, r2 := rec("a", "x", "alpha"), rec("b", "x", "beta")
	if n, _ := ix.Upsert(ctx, r1, r2); n != 2 || e.docs != 2 {
		t.Fatalf("first upsert changed %d, embedded %d", n, e.docs)
	}
	if n, _ := ix.Upsert(ctx, r1, r2); n != 0 || e.docs != 2 {
		t.Fatalf("unchanged upsert changed %d, embedded %d", n, e.docs)
	}
	r2.Text = "gamma"
	if n, _ := ix.Upsert(ctx, r1, r2); n != 1 || e.docs != 3 {
		t.Fatalf("one changed record: changed %d, embedded %d", n, e.docs)
	}
	if hits, _ := ix.Search(ctx, "beta", BM25, Filter{}, 0); len(hits) != 0 {
		t.Errorf("stale term still matches: %v", hits)
	}
}

func TestDeleteRemovesEverything(t *testing.T) {
	ix := New(embed.Hashing{Dim: 32})
	ix.Upsert(ctx, rec("a", "x", "unique token"), rec("b", "x", "other words"))
	ix.Delete("a")
	for _, m := range []Method{BM25, Dense, Hybrid} {
		hits, _ := ix.Search(ctx, "unique token", m, Filter{}, 0)
		for _, h := range hits {
			if h.Key == "a" {
				t.Errorf("%s returns deleted record", m)
			}
		}
	}
	if _, ok := ix.postings["unique"]; ok {
		t.Error("posting list for a deleted record's term survives")
	}
	if ix.totalLen != len(Tokenize("other words")) {
		t.Errorf("totalLen = %d after delete", ix.totalLen)
	}
}

// An index reached by any sequence of upserts and deletes scores every query
// exactly like one built from scratch with the same final records.
func TestIncrementalEqualsRebuild(t *testing.T) {
	words := strings.Fields("pod node service deploy scale cpu memory secret config volume route policy mesh tls cert")
	rng := rand.New(rand.NewSource(1))
	text := func() string {
		var w []string
		for i := 0; i < 3+rng.Intn(8); i++ {
			w = append(w, words[rng.Intn(len(words))])
		}
		return strings.Join(w, " ")
	}
	for trial := 0; trial < 50; trial++ {
		inc := New(embed.Hashing{Dim: 64})
		state := map[string]registry.Record{}
		for step := 0; step < 40; step++ {
			key := string(rune('a' + rng.Intn(12)))
			if rng.Intn(4) == 0 {
				inc.Delete(key)
				delete(state, key)
			} else {
				r := rec(key, "x", text())
				inc.Upsert(ctx, r)
				state[key] = r
			}
		}
		full := New(embed.Hashing{Dim: 64})
		var all []registry.Record
		for _, r := range state {
			all = append(all, r)
		}
		full.Upsert(ctx, all...)
		for _, q := range []string{"pod cpu", "secret tls cert", "mesh route policy", "volume"} {
			for _, m := range []Method{BM25, Dense, Hybrid} {
				a, _ := inc.Search(ctx, q, m, Filter{}, 0)
				b, _ := full.Search(ctx, q, m, Filter{}, 0)
				if len(a) != len(b) {
					t.Fatalf("trial %d %s %q: %d vs %d hits", trial, m, q, len(a), len(b))
				}
				for i := range a {
					if a[i].Key != b[i].Key || math.Abs(a[i].Score-b[i].Score) > 1e-9 {
						t.Fatalf("trial %d %s %q rank %d: %s %.12f vs %s %.12f", trial, m, q, i, a[i].Key, a[i].Score, b[i].Key, b[i].Score)
					}
				}
			}
		}
	}
}

func loadModels(t *testing.T, mvs ...string) []registry.Record {
	t.Helper()
	if _, err := os.Stat(filepath.Join(corpusRoot, "models")); err != nil {
		t.Skip("corpus not fetched: run scripts/fetch_corpus.sh")
	}
	recs, err := registry.LoadCorpus(corpusRoot, mvs)
	if err != nil {
		t.Fatal(err)
	}
	return recs
}

// Kubernetes v1.36.1 → v1.37.1 moves six kinds to a new apiVersion. After
// Reconcile, no ranking may return the old version.
func TestReconcileDropsStaleVersions(t *testing.T) {
	ix := New(embed.Hashing{Dim: 256})
	if _, err := ix.Reconcile(ctx, loadModels(t, "kubernetes@v1.36.1", "cert-manager@v1.21.3")); err != nil {
		t.Fatal(err)
	}
	moved := map[string][2]string{
		"ClusterTrustBundle":      {"certificates.k8s.io/v1alpha1", "certificates.k8s.io/v1"},
		"DeviceTaintRule":         {"resource.k8s.io/v1alpha3", "resource.k8s.io/v1"},
		"PodCertificateRequest":   {"certificates.k8s.io/v1beta1", "certificates.k8s.io/v1"},
		"PodGroup":                {"scheduling.k8s.io/v1alpha2", "scheduling.k8s.io/v1alpha3"},
		"StorageVersionMigration": {"storagemigration.k8s.io/v1beta1", "storagemigration.k8s.io/v1"},
		"Workload":                {"scheduling.k8s.io/v1alpha2", "scheduling.k8s.io/v1alpha3"},
	}
	apiOf := func(kind string, m Method) []string {
		hits, err := ix.Search(ctx, kind, m, Filter{Type: registry.Component, Model: "kubernetes"}, 0)
		if err != nil {
			t.Fatal(err)
		}
		var out []string
		for _, h := range hits {
			if h.Record.Kind == kind {
				out = append(out, h.Record.ModelVersion+" "+h.Record.APIVersion)
			}
		}
		return out
	}
	for kind, v := range moved {
		if got := apiOf(kind, BM25); !reflect.DeepEqual(got, []string{"v1.36.1 " + v[0]}) {
			t.Fatalf("before reconcile %s = %v", kind, got)
		}
	}

	diff, err := ix.Reconcile(ctx, loadModels(t, "kubernetes@v1.37.1", "cert-manager@v1.21.3"))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("reconcile: %d added, %d updated, %d deleted, %d unchanged", len(diff.Added), len(diff.Updated), len(diff.Deleted), len(diff.Unchanged))
	if len(diff.Unchanged) == 0 || len(diff.Deleted) == 0 {
		t.Fatalf("diff = %+v", diff)
	}
	for kind, v := range moved {
		for _, m := range []Method{BM25, Dense, Hybrid} {
			if got := apiOf(kind, m); !reflect.DeepEqual(got, []string{"v1.37.1 " + v[1]}) {
				t.Errorf("after reconcile %s via %s = %v, want only %s", kind, m, got, v[1])
			}
		}
	}

	// Removing a model removes every trace of it.
	ix.Reconcile(ctx, loadModels(t, "kubernetes@v1.37.1"))
	for _, m := range []Method{BM25, Dense, Hybrid} {
		hits, _ := ix.Search(ctx, "cert-manager Certificate Issuer ACME", m, Filter{}, 0)
		for _, h := range hits {
			if h.Record.Model == "cert-manager" {
				t.Errorf("%s returns %s after cert-manager was removed", m, h.Key)
			}
		}
	}
}

func BenchmarkSearch(b *testing.B) {
	recs, err := registry.LoadCorpus(corpusRoot, []string{"kubernetes@v1.37.1", "kube-prometheus-stack@92.10.1",
		"istio-base@1.16.0", "kyverno@v1.19.1", "cert-manager@v1.21.3", "keda@v2.21.0", "linkerd@edge-26.11.1"})
	if err != nil {
		b.Skip("corpus not fetched")
	}
	ix := New(embed.Hashing{Dim: 384})
	ix.Upsert(ctx, recs...)
	for _, m := range []Method{Substring, BM25, Dense, Hybrid} {
		b.Run(string(m), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				ix.Search(ctx, "autoscale pods on CPU usage", m, Filter{}, 10)
			}
		})
	}
}

// Every field of a record is part of its content hash: a display-name-only change
// replaces the record, so substring search (which reads the display name) is not stale.
func TestDisplayNameOnlyChangeIsApplied(t *testing.T) {
	r := registry.Record{Key: "component:k@1/Pod@v1", Type: registry.Component, Model: "k", ModelVersion: "1",
		Kind: "Pod", APIVersion: "v1", DisplayName: "Pod", Text: "pod"}
	ix := New(nil)
	ix.Upsert(ctx, r)
	r.DisplayName = "Workload Pod"
	if n, _ := ix.Upsert(ctx, r); n != 1 {
		t.Fatalf("display-name change skipped (changed %d)", n)
	}
	hits, _ := ix.Search(ctx, "workload", Substring, Filter{}, 0)
	if len(hits) != 1 {
		t.Errorf("substring search does not see the new display name: %v", hits)
	}
}

func TestModelRecordsAreOptIn(t *testing.T) {
	m := registry.Record{Key: "model:mesh@1", Type: registry.Model, Model: "mesh", ModelVersion: "1", Kind: "mesh", Text: "service mesh model"}
	c := rec("relationship:mesh@1/x", "edge", "service mesh link")
	ix := New(nil)
	ix.Upsert(ctx, m, c)
	count := func(f Filter) int {
		hits, _ := ix.Search(ctx, "service mesh", BM25, f, 0)
		return len(hits)
	}
	if count(Filter{}) != 1 || count(Filter{IncludeModels: true}) != 2 || count(Filter{Type: registry.Model}) != 1 {
		t.Errorf("default %d, includeModels %d, type=model %d", count(Filter{}), count(Filter{IncludeModels: true}), count(Filter{Type: registry.Model}))
	}
}

// gatedEmbedder blocks each EmbedDocuments call until released, and reports entry.
type gatedEmbedder struct {
	entered, release chan struct{}
	dims             []int // vector length per call; the last one repeats
	calls            int
}

func (g *gatedEmbedder) ID() string { return "gated" }

func (g *gatedEmbedder) EmbedDocuments(_ context.Context, texts []string) ([][]float32, error) {
	if g.entered != nil {
		g.entered <- struct{}{}
		<-g.release
	}
	dim := 1
	if len(g.dims) > 0 {
		dim = g.dims[min(g.calls, len(g.dims)-1)]
	}
	g.calls++
	out := make([][]float32, len(texts))
	for i := range out {
		out[i] = make([]float32, dim)
		out[i][0] = 1
	}
	return out, nil
}

func (g *gatedEmbedder) EmbedQuery(context.Context, string) ([]float32, error) {
	return []float32{1, 1}, nil
}

func TestConcurrentReconcilesAreSerialised(t *testing.T) {
	g := &gatedEmbedder{entered: make(chan struct{}), release: make(chan struct{})}
	ix := New(g)
	done := make(chan error, 2)
	for _, k := range []string{"a", "b"} {
		go func() {
			_, err := ix.Reconcile(ctx, []registry.Record{{Key: k, Type: registry.Component, Text: k}})
			done <- err
		}()
	}
	for i := 0; i < 2; i++ {
		select {
		case <-g.entered:
		case <-time.After(5 * time.Second):
			t.Fatal("reconcile did not reach embedding")
		}
		// While one reconcile embeds, the other must wait for it.
		select {
		case <-g.entered:
			t.Fatal("two reconciles embedded at once")
		case <-time.After(50 * time.Millisecond):
		}
		g.release <- struct{}{}
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	}
	if ix.Len() != 1 {
		t.Fatalf("index holds %d records; each reconcile asked for exactly one", ix.Len())
	}
}

func TestMismatchedVectorDimensionsAreErrors(t *testing.T) {
	ix := New(&gatedEmbedder{dims: []int{1, 3}})
	if _, err := ix.Upsert(ctx, registry.Record{Key: "a", Type: registry.Component, Text: "x"}); err != nil {
		t.Fatal(err)
	}
	if _, err := ix.Search(ctx, "x", Dense, Filter{}, 10); err == nil {
		t.Error("a 2-dimensional query against 1-dimensional vectors must be an error")
	}
	if _, err := ix.Upsert(ctx, registry.Record{Key: "b", Type: registry.Component, Text: "y"}); err == nil {
		t.Error("a 3-dimensional document vector in a 1-dimensional index must be an error")
	}
	if ix.Len() != 1 {
		t.Errorf("a rejected upsert changed the index: %d records", ix.Len())
	}
}
