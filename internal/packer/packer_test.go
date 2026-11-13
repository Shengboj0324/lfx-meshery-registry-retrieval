package packer

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/embed"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/index"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/registry"
)

var ctx = context.Background()

func corpus(t *testing.T) ([]registry.Record, *index.Index) {
	t.Helper()
	if _, err := os.Stat("../../.upstream/meshery/models"); err != nil {
		t.Skip("corpus not fetched: run scripts/fetch_corpus.sh")
	}
	list, _ := registry.ReadCorpusList("../../corpus.txt")
	recs, err := registry.LoadCorpus("../../.upstream/meshery", list)
	if err != nil {
		t.Fatal(err)
	}
	ix := index.New(embed.Hashing{Dim: 256})
	if _, err := ix.Upsert(ctx, recs...); err != nil {
		t.Fatal(err)
	}
	return recs, ix
}

func TestBudgetIsNeverExceeded(t *testing.T) {
	recs, ix := corpus(t)
	for _, intent := range []string{"expose a deployment through a service and ingress", "autoscale pods on CPU", "Prometheus scrape ServiceMonitor"} {
		for budget := 0; budget <= 4000; budget += 50 {
			c, err := Pack(ctx, ix, recs, intent, budget, index.Filter{})
			if err != nil {
				t.Fatal(err)
			}
			sum := 0
			for _, e := range append(append([]Entry{}, c.Records...), c.Relationships...) {
				sum += EntryTokens(e)
			}
			if c.TokensUsed != sum || c.TokensUsed > budget {
				t.Fatalf("%q budget %d: tokensUsed %d, entries sum %d", intent, budget, c.TokensUsed, sum)
			}
			if c.Validity != "not-validated" || c.ValidateWith == "" {
				t.Fatalf("context claims validity %q", c.Validity)
			}
		}
	}
}

func TestOnlyRegisteredRelationshipsBetweenSelectedKinds(t *testing.T) {
	recs, ix := corpus(t)
	byKey := map[string]registry.Record{}
	for _, r := range recs {
		byKey[r.Key] = r
	}
	c, err := Pack(ctx, ix, recs, "expose a deployment through a service and ingress", 100000, index.Filter{})
	if err != nil {
		t.Fatal(err)
	}
	refs := map[string]bool{}
	for _, e := range c.Records {
		if r := byKey[e.Key]; r.Type == registry.Component {
			refs[r.Model+"/"+r.Kind] = true
		}
	}
	if len(c.Relationships) == 0 {
		t.Fatal("no relationships added for a service/deployment/ingress intent")
	}
	for _, e := range c.Relationships {
		r, ok := byKey[e.Key]
		if !ok || r.Type != registry.Relationship {
			t.Fatalf("relationship %s is not a registered record", e.Key)
		}
		if countNamed(r, refs) < 2 {
			t.Errorf("%s names fewer than two packed model/kind endpoints (%v → %v)", e.Key, r.FromRefs, r.ToRefs)
		}
	}
	if c.Truncated || len(c.Dropped) > 0 {
		t.Errorf("unbounded budget truncated: %+v", c.Dropped)
	}
}

func TestTightBudgetFallsBackToCompactForm(t *testing.T) {
	recs, ix := corpus(t)
	c, err := Pack(ctx, ix, recs, "autoscale pods on CPU", 120, index.Filter{})
	if err != nil {
		t.Fatal(err)
	}
	if !c.Truncated || len(c.Dropped) == 0 {
		t.Fatalf("budget 120 should truncate: %+v", c)
	}
	compact := 0
	for _, e := range c.Records {
		if e.Form == "compact" {
			compact++
		}
	}
	if compact == 0 {
		t.Errorf("no compact entries under a tight budget: %+v", c.Records)
	}
}

// A registered relationship between two packed kinds is packed before weaker
// records, even when the budget is tight.
func TestConnectingRelationshipComesBeforeWeakerRecords(t *testing.T) {
	comp := func(kind, text string) registry.Record {
		return registry.Record{Key: "component:k@1/" + kind + "@v1", Type: registry.Component, Model: "k",
			ModelVersion: "1", Kind: kind, APIVersion: "v1", Text: text, Compact: kind + " v1"}
	}
	hpa := comp("HorizontalPodAutoscaler", "autoscale deployment cpu autoscale cpu")
	dep := comp("Deployment", "deployment replicas autoscale")
	weak := comp("LimitRange", "cpu limits for a namespace "+strings.Repeat("filler ", 40))
	link := registry.Record{Key: "relationship:k@1/edge.non-binding.reference/abc", Type: registry.Relationship,
		Model: "k", ModelVersion: "1", Kind: "edge", RelType: "non-binding", RelSubType: "reference",
		FromKinds: []string{"Deployment"}, ToKinds: []string{"HorizontalPodAutoscaler"},
		FromRefs: []string{"k/Deployment"}, ToRefs: []string{"k/HorizontalPodAutoscaler"},
		Text: "edge/non-binding/reference: allows Deployment → HorizontalPodAutoscaler", Compact: "Deployment → HPA"}
	all := []registry.Record{hpa, dep, weak, link}
	ix := index.New(nil) // BM25 only
	ix.Upsert(ctx, all...)

	entry := func(r registry.Record, form, text string, score float64) int {
		return EntryTokens(Entry{Key: r.Key, Form: form, Score: score, Text: text})
	}
	// Scores are not known in advance; a few tokens of slack cover their digits.
	budget := entry(hpa, "full", hpa.Text, 0) + entry(dep, "full", dep.Text, 0) + entry(link, "full", link.Text, 0) + 12
	c, err := Pack(ctx, ix, all, "autoscale a deployment on cpu", budget, index.Filter{})
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Relationships) != 1 || c.Relationships[0].Key != link.Key {
		t.Fatalf("relationships = %+v, records = %+v", c.Relationships, c.Records)
	}
	for _, e := range c.Records {
		if e.Key == weak.Key {
			t.Errorf("weaker record packed ahead of the connecting relationship")
		}
	}
}

func TestRelationshipsRespectFiltersAndModels(t *testing.T) {
	comp := func(model, kind, text string) registry.Record {
		return registry.Record{Key: "component:" + model + "@1/" + kind + "@v1", Type: registry.Component, Model: model,
			ModelVersion: "1", Kind: kind, APIVersion: "v1", Text: text, Compact: kind}
	}
	link := func(model, from, to string) registry.Record {
		return registry.Record{Key: "relationship:" + model + "@1/edge.non-binding.network/" + from + to, Type: registry.Relationship,
			Model: model, ModelVersion: "1", Kind: "edge", RelType: "non-binding", RelSubType: "network",
			FromKinds: []string{"Gateway"}, ToKinds: []string{"Route"},
			FromRefs: []string{from}, ToRefs: []string{to}, Text: "gateway route link", Compact: "link"}
	}
	gw, route := comp("mesh", "Gateway", "gateway traffic"), comp("mesh", "Route", "route traffic")
	own := link("mesh", "mesh/Gateway", "mesh/Route")
	other := link("other", "other/Gateway", "other/Route") // same kind names, another model
	all := []registry.Record{gw, route, own, other}
	ix := index.New(nil)
	ix.Upsert(ctx, all...)

	rels := func(f index.Filter) []string {
		c, err := Pack(ctx, ix, all, "gateway route traffic", 10000, f)
		if err != nil {
			t.Fatal(err)
		}
		var keys []string
		for _, e := range c.Relationships {
			keys = append(keys, e.Key)
		}
		return keys
	}
	if got := rels(index.Filter{Type: registry.Component}); len(got) != 0 {
		t.Errorf("type=component still adds relationships: %v", got)
	}
	if got := rels(index.Filter{Model: "mesh", Type: registry.Component}); len(got) != 0 {
		t.Errorf("type filter ignored: %v", got)
	}
	got := rels(index.Filter{Model: "mesh"})
	if len(got) != 1 || got[0] != own.Key {
		t.Errorf("model=mesh relationships = %v, want only %s (not the same-named kinds of model other)", got, own.Key)
	}
	if got := rels(index.Filter{Model: "elsewhere"}); len(got) != 0 {
		t.Errorf("model filter ignored: %v", got)
	}
}

func TestRelationshipRankedBeforeItsEndpointsIsPackedOnce(t *testing.T) {
	recs := []registry.Record{
		{Key: "rel", Type: registry.Relationship, Model: "m", Text: "needle", Compact: "link",
			FromRefs: []string{"m/A"}, ToRefs: []string{"m/B"}},
		{Key: "a", Type: registry.Component, Model: "m", Kind: "A", Text: "needle irrelevant words added", Compact: "A"},
		{Key: "b", Type: registry.Component, Model: "m", Kind: "B", Text: "needle more irrelevant words added here", Compact: "B"},
	}
	ix := index.New(nil)
	if _, err := ix.Upsert(ctx, recs...); err != nil {
		t.Fatal(err)
	}
	out, err := Pack(ctx, ix, recs, "needle", 10000, index.Filter{})
	if err != nil {
		t.Fatal(err)
	}
	counts := map[string]int{}
	for _, e := range append(out.Records, out.Relationships...) {
		counts[e.Key]++
	}
	if counts["rel"] != 1 || counts["a"] != 1 || counts["b"] != 1 {
		t.Errorf("each record must be packed once: %v", counts)
	}
}
