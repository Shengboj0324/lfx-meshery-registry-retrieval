package eval

import (
	"math"
	"os"
	"testing"

	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/registry"
)

func TestScore(t *testing.T) {
	rel := map[string]int{"a": 3, "b": 2, "c": 1}
	s := Score([]string{"x", "b", "a", "y", "z", "c"}, rel)
	if s.Recall5 != 2.0/3 || s.Recall10 != 1 {
		t.Errorf("recall = %v, %v", s.Recall5, s.Recall10)
	}
	if s.FirstValidRank != 2 || s.RR != 0.5 {
		t.Errorf("first valid = %d, RR %v", s.FirstValidRank, s.RR)
	}
	dcg := 3/math.Log2(3) + 7/math.Log2(4) + 1/math.Log2(7)
	idcg := 7/math.Log2(2) + 3/math.Log2(3) + 1/math.Log2(4)
	if math.Abs(s.NDCG10-dcg/idcg) > 1e-12 {
		t.Errorf("nDCG = %v, want %v", s.NDCG10, dcg/idcg)
	}
	if p := Score([]string{"a", "b", "c"}, rel); p.NDCG10 != 1 {
		t.Errorf("perfect ranking nDCG = %v", p.NDCG10)
	}
	// A grade-1 hit alone gives no reciprocal rank: it is context, not an answer.
	if g1 := Score([]string{"c"}, rel); g1.RR != 0 {
		t.Errorf("RR from a grade-1 hit = %v", g1.RR)
	}
}

func TestPairedBootstrapIsSeeded(t *testing.T) {
	a := []float64{0.1, 0.5, 0.3, 0.9, 0.2}
	b := []float64{0.4, 0.5, 0.6, 0.8, 0.7}
	m1, lo1, hi1 := PairedBootstrap(a, b, 2000, 1)
	m2, lo2, hi2 := PairedBootstrap(a, b, 2000, 1)
	if m1 != m2 || lo1 != lo2 || hi1 != hi2 {
		t.Fatal("same seed, different interval")
	}
	if math.Abs(m1-0.2) > 1e-12 || !(lo1 <= m1 && m1 <= hi1) {
		t.Errorf("mean %v interval [%v, %v]", m1, lo1, hi1)
	}
}

func TestClassify(t *testing.T) {
	istio := registry.Record{Key: "i", Type: registry.Component, Model: "istio-base", Kind: "AuthorizationPolicy"}
	linkerd := registry.Record{Key: "l", Type: registry.Component, Model: "linkerd", Kind: "AuthorizationPolicy"}
	rel := registry.Record{Key: "r", Type: registry.Relationship, FromKinds: []string{"Service"}, ToKinds: []string{"Deployment"}}
	rev := registry.Record{Key: "v", Type: registry.Relationship, FromKinds: []string{"Deployment"}, ToKinds: []string{"Service"}}
	recs := map[string]registry.Record{"i": istio, "l": linkerd, "r": rel, "v": rev}
	q := Query{Relevant: map[string]int{"i": 3, "r": 3}}
	if got := Classify(Query{Relevant: map[string]int{"i": 3}}, rev, recs); got != OtherType {
		t.Errorf("relationship hit for a component query: %s", got)
	}
	cases := map[string]registry.Record{CrossModel: linkerd, WrongDirection: rev,
		TopicalDrift: {Type: registry.Component, Kind: "Pod"}, ListKind: {Type: registry.Component, Kind: "PodList", IsList: true}}
	for want, hit := range cases {
		if got := Classify(q, hit, recs); got != want {
			t.Errorf("Classify(%s) = %s, want %s", hit.Kind, got, want)
		}
	}
	if got := Classify(Query{Relevant: map[string]int{}}, istio, recs); got != NoAnswer {
		t.Errorf("no-answer query: %s", got)
	}
}

// Every judgement in eval/queries.json must resolve against the corpus.
func TestQueriesResolve(t *testing.T) {
	if _, err := os.Stat("../../.upstream/meshery/models"); err != nil {
		t.Skip("corpus not fetched: run scripts/fetch_corpus.sh")
	}
	list, _ := registry.ReadCorpusList("../../corpus.txt")
	recs, err := registry.LoadCorpus("../../.upstream/meshery", list)
	if err != nil {
		t.Fatal(err)
	}
	qs, err := LoadQueries("../../eval/queries.json", recs)
	if err != nil {
		t.Fatal(err)
	}
	ids := map[string]bool{}
	for _, q := range qs {
		if ids[q.ID] {
			t.Errorf("duplicate id %s", q.ID)
		}
		ids[q.ID] = true
		if (q.Class == "no-answer") != (len(q.Relevant) == 0) {
			t.Errorf("%s: class %s with %d judgements", q.ID, q.Class, len(q.Relevant))
		}
	}
	if len(qs) != 53 {
		t.Errorf("%d queries", len(qs))
	}
}
