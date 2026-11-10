// Package eval scores rankings against graded queries: Recall@k, MRR, nDCG@k,
// paired bootstrap intervals, and a taxonomy of irrelevant hits.
package eval

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"strings"

	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/index"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/registry"
)

// Query is one graded query; Relevant maps record keys to grades 1–3.
type Query struct {
	ID       string         `json:"id"`
	Class    string         `json:"class"`
	Text     string         `json:"text"`
	Note     string         `json:"note,omitempty"`
	Patterns []Judgement    `json:"relevant"`
	Relevant map[string]int `json:"-"`
}

// Judgement is a grade for every record matching a pattern:
// component "model/Kind", or relationship "model:From->To/subType".
type Judgement struct {
	Component    string `json:"component,omitempty"`
	Relationship string `json:"relationship,omitempty"`
	Grade        int    `json:"grade"`
}

// LoadQueries reads the query file and resolves every pattern against recs.
// A pattern that matches no record is an error, so judgements cannot silently rot.
func LoadQueries(path string, recs []registry.Record) ([]Query, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var file struct {
		Queries []Query `json:"queries"`
	}
	if err := json.Unmarshal(raw, &file); err != nil {
		return nil, err
	}
	for i := range file.Queries {
		q := &file.Queries[i]
		q.Relevant = map[string]int{}
		for _, j := range q.Patterns {
			keys := resolve(j, recs)
			if len(keys) == 0 {
				return nil, fmt.Errorf("%s: no record matches %+v", q.ID, j)
			}
			for _, k := range keys {
				q.Relevant[k] = max(q.Relevant[k], j.Grade)
			}
		}
	}
	return file.Queries, nil
}

func resolve(j Judgement, recs []registry.Record) []string {
	var out []string
	if j.Component != "" {
		model, kind, _ := strings.Cut(j.Component, "/")
		for _, r := range recs {
			if r.Type == registry.Component && r.Model == model && r.Kind == kind {
				out = append(out, r.Key)
			}
		}
		return out
	}
	model, rest, _ := strings.Cut(j.Relationship, ":")
	pair, sub, _ := strings.Cut(rest, "/")
	from, to, _ := strings.Cut(pair, "->")
	for _, r := range recs {
		if r.Type == registry.Relationship && r.Model == model && r.RelSubType == sub &&
			contains(r.FromKinds, from) && contains(r.ToKinds, to) {
			out = append(out, r.Key)
		}
	}
	return out
}

func contains(xs []string, x string) bool {
	for _, y := range xs {
		if y == x {
			return true
		}
	}
	return false
}

// Scores are one query's metrics for one ranking.
type Scores struct {
	Recall5, Recall10, RR, NDCG10 float64
	FirstValidRank                int // rank of the first hit with grade ≥ 2, 0 if none in the ranking
}

// Score computes, for ranking keys and graded relevance rel (grade ≥ 1 counts as relevant):
//
//	Recall@k = |Rel ∩ top_k| / |Rel|
//	RR       = 1 / rank of the first hit with grade ≥ 2
//	nDCG@k   = Σ_{i≤k} (2^{g_i} − 1)/log2(i+1) / IDCG@k
func Score(ranking []string, rel map[string]int) Scores {
	var s Scores
	if len(rel) == 0 {
		return s
	}
	hit := func(k int) float64 {
		n := 0
		for i, key := range ranking {
			if i >= k {
				break
			}
			if rel[key] > 0 {
				n++
			}
		}
		return float64(n) / float64(len(rel))
	}
	s.Recall5, s.Recall10 = hit(5), hit(10)
	for i, key := range ranking {
		if rel[key] >= 2 {
			s.FirstValidRank = i + 1
			s.RR = 1 / float64(i+1)
			break
		}
	}
	s.NDCG10 = dcg(ranking, rel, 10) / idcg(rel, 10)
	return s
}

func dcg(ranking []string, rel map[string]int, k int) float64 {
	var d float64
	for i, key := range ranking {
		if i >= k {
			break
		}
		d += (math.Pow(2, float64(rel[key])) - 1) / math.Log2(float64(i+2))
	}
	return d
}

func idcg(rel map[string]int, k int) float64 {
	grades := make([]int, 0, len(rel))
	for _, g := range rel {
		grades = append(grades, g)
	}
	sort.Sort(sort.Reverse(sort.IntSlice(grades)))
	var d float64
	for i, g := range grades {
		if i >= k {
			break
		}
		d += (math.Pow(2, float64(g)) - 1) / math.Log2(float64(i+2))
	}
	return d
}

// PairedBootstrap returns the mean of b−a and its 95% percentile interval over
// `samples` resamples of the paired query-level values, with a fixed seed.
func PairedBootstrap(a, b []float64, samples int, seed int64) (mean, lo, hi float64) {
	n := len(a)
	diff := make([]float64, n)
	for i := range a {
		diff[i] = b[i] - a[i]
		mean += diff[i]
	}
	mean /= float64(n)
	rng := rand.New(rand.NewSource(seed))
	means := make([]float64, samples)
	for s := range means {
		var sum float64
		for i := 0; i < n; i++ {
			sum += diff[rng.Intn(n)]
		}
		means[s] = sum / float64(n)
	}
	sort.Float64s(means)
	return mean, means[int(0.025*float64(samples))], means[int(0.975*float64(samples))-1]
}

// Error categories for a hit graded 0 in the top k.
const (
	NoAnswer       = "no answer exists"
	CrossModel     = "same kind, other model"
	VersionMisfit  = "same kind, other apiVersion"
	ListKind       = "*List kind"
	WrongDirection = "relationship, reversed direction"
	OtherType      = "other entity type"
	TopicalDrift   = "topical drift"
)

// Classify names why hit is wrong for q (hit must be graded 0).
func Classify(q Query, hit registry.Record, recs map[string]registry.Record) string {
	if len(q.Relevant) == 0 {
		return NoAnswer
	}
	if hit.IsList {
		return ListKind
	}
	for key := range q.Relevant {
		r := recs[key]
		if hit.Type == registry.Component && r.Type == registry.Component && r.Kind == hit.Kind {
			if r.Model != hit.Model {
				return CrossModel
			}
			return VersionMisfit
		}
		if hit.Type == registry.Relationship && r.Type == registry.Relationship &&
			sameSet(hit.FromKinds, r.ToKinds) && sameSet(hit.ToKinds, r.FromKinds) {
			return WrongDirection
		}
	}
	for key := range q.Relevant {
		if recs[key].Type == hit.Type {
			return TopicalDrift
		}
	}
	return OtherType // e.g. a relationship when only components are relevant
}

func sameSet(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// Keys returns the keys of hits in order.
func Keys(hits []index.Hit) []string {
	out := make([]string, len(hits))
	for i, h := range hits {
		out[i] = h.Key
	}
	return out
}

// Percentile returns the p-th percentile (0–100) of xs by nearest rank.
func Percentile(xs []float64, p float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	i := int(math.Ceil(p/100*float64(len(s)))) - 1
	return s[max(0, min(i, len(s)-1))]
}
