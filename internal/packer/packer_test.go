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
				sum += Tokens(e.Text)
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
	kinds := map[string]bool{}
	for _, e := range c.Records {
		if r := byKey[e.Key]; r.Type == registry.Component {
			kinds[r.Kind] = true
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
		if countNamed(r, kinds) < 2 {
			t.Errorf("%s names fewer than two selected kinds (%v → %v)", e.Key, r.FromKinds, r.ToKinds)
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
		Text: "edge/non-binding/reference: allows Deployment → HorizontalPodAutoscaler", Compact: "Deployment → HPA"}
	all := []registry.Record{hpa, dep, weak, link}
	ix := index.New(nil) // BM25 only
	ix.Upsert(ctx, all...)

	budget := Tokens(hpa.Text) + Tokens(dep.Text) + Tokens(link.Text)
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
