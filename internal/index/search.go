package index

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/registry"
)

// Method selects the ranking.
type Method string

const (
	// Substring reproduces Meshery's registry search today: components whose
	// display name contains the query (case-insensitive), ordered by display name,
	// with no relevance score.
	Substring Method = "substring"
	BM25      Method = "bm25"
	Dense     Method = "dense"
	Hybrid    Method = "hybrid" // reciprocal rank fusion of BM25 and Dense
)

// Methods lists every method in report order.
var Methods = []Method{Substring, BM25, Dense, Hybrid}

// Filter restricts candidates before ranking. Empty fields match everything.
type Filter struct {
	Type          string `json:"type,omitempty"`
	Model         string `json:"model,omitempty"`
	ModelVersion  string `json:"modelVersion,omitempty"`
	APIVersion    string `json:"apiVersion,omitempty"`
	IncludeLists  bool   `json:"includeLists,omitempty"`  // *List kinds are excluded unless set
	IncludeModels bool   `json:"includeModels,omitempty"` // model records are excluded unless set or Type is "model"
}

func (f Filter) match(r registry.Record) bool {
	if r.Type == registry.Model && f.Type != registry.Model && !f.IncludeModels {
		return false
	}
	return (f.Type == "" || r.Type == f.Type) &&
		(f.Model == "" || r.Model == f.Model) &&
		(f.ModelVersion == "" || r.ModelVersion == f.ModelVersion) &&
		(f.APIVersion == "" || r.APIVersion == f.APIVersion) &&
		(f.IncludeLists || !r.IsList)
}

func (f Filter) describe() []string {
	var out []string
	for _, kv := range [][2]string{{"type", f.Type}, {"model", f.Model}, {"modelVersion", f.ModelVersion}, {"apiVersion", f.APIVersion}} {
		if kv[1] != "" {
			out = append(out, kv[0]+"="+kv[1])
		}
	}
	if !f.IncludeLists {
		out = append(out, "exclude *List kinds")
	}
	if !f.IncludeModels && f.Type != registry.Model {
		out = append(out, "exclude model records")
	}
	return out
}

// AllowsRelationship reports whether the filter admits a relationship added to a
// context because it connects selected records: type, model and model version
// apply; component-only fields (apiVersion, *List) do not.
func (f Filter) AllowsRelationship(r registry.Record) bool {
	return r.Type == registry.Relationship &&
		(f.Type == "" || f.Type == registry.Relationship) &&
		(f.Model == "" || r.Model == f.Model) &&
		(f.ModelVersion == "" || r.ModelVersion == f.ModelVersion)
}

// Explanation says why a record ranked where it did.
type Explanation struct {
	BM25      float64            `json:"bm25,omitempty"`
	TermScore map[string]float64 `json:"termScore,omitempty"` // BM25 contribution of each query term
	Cosine    *float64           `json:"cosine,omitempty"`
	BM25Rank  int                `json:"bm25Rank,omitempty"`  // 1-based, 0 if not ranked
	DenseRank int                `json:"denseRank,omitempty"` // 1-based, 0 if not ranked
	RRF       float64            `json:"rrf,omitempty"`
	Filters   []string           `json:"filters,omitempty"`
}

// Hit is one ranked record.
type Hit struct {
	Key         string          `json:"key"`
	Rank        int             `json:"rank"`
	Score       float64         `json:"score"`
	Record      registry.Record `json:"-"`
	Explanation Explanation     `json:"explanation"`
}

// Search returns at most k hits (all if k <= 0), best first; ties are broken by key.
func (ix *Index) Search(ctx context.Context, query string, method Method, f Filter, k int) ([]Hit, error) {
	var hits []Hit
	switch method {
	case Substring:
		hits = ix.substring(query, f)
	case BM25:
		hits = ix.bm25(query, f)
	case Dense, Hybrid:
		if ix.embedder == nil {
			return nil, fmt.Errorf("%s search needs an embedder", method)
		}
		qv, err := ix.embedder.EmbedQuery(ctx, query)
		if err != nil {
			return nil, fmt.Errorf("embed query: %w", err)
		}
		dense, err := ix.dense(normalise(qv), f)
		if err != nil {
			return nil, err
		}
		if method == Dense {
			hits = dense
		} else {
			hits = fuse(ix.bm25(query, f), dense)
		}
	default:
		return nil, fmt.Errorf("unknown method %q", method)
	}
	filters := f.describe()
	for i := range hits {
		hits[i].Rank = i + 1
		hits[i].Explanation.Filters = filters
	}
	if k > 0 && len(hits) > k {
		hits = hits[:k]
	}
	return hits, nil
}

func (ix *Index) substring(query string, f Filter) []Hit {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	q := strings.ToLower(strings.TrimSpace(query))
	var hits []Hit
	for key, d := range ix.docs {
		r := d.rec
		if r.Type != registry.Component || !f.match(r) || q == "" {
			continue
		}
		if strings.Contains(strings.ToLower(r.DisplayName), q) {
			hits = append(hits, Hit{Key: key, Record: r})
		}
	}
	sort.Slice(hits, func(i, j int) bool {
		a, b := hits[i].Record.DisplayName, hits[j].Record.DisplayName
		if a != b {
			return a < b
		}
		return hits[i].Key < hits[j].Key
	})
	return hits
}

// bm25 scores
//
//	Σ_q IDF(q)·f(q,D)·(k1+1) / (f(q,D) + k1·(1 − b + b·|D|/avgdl)),  IDF(q) = ln(1 + (N − n_q + 0.5)/(n_q + 0.5))
//
// with N, n_q and avgdl over the whole index (not only the filtered candidates),
// so a filter changes which records are returned but not their scores.
func (ix *Index) bm25(query string, f Filter) []Hit {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	n := float64(len(ix.docs))
	if n == 0 {
		return nil
	}
	avgdl := float64(ix.totalLen) / n
	terms := uniqueSorted(Tokenize(query))
	scores := map[string]*Hit{}
	for _, t := range terms {
		post := ix.postings[t]
		if len(post) == 0 {
			continue
		}
		nq := float64(len(post))
		idf := math.Log(1 + (n-nq+0.5)/(nq+0.5))
		for key, tf := range post {
			d := ix.docs[key]
			if !f.match(d.rec) {
				continue
			}
			ftf := float64(tf)
			s := idf * ftf * (K1 + 1) / (ftf + K1*(1-B+B*float64(d.length)/avgdl))
			h := scores[key]
			if h == nil {
				h = &Hit{Key: key, Record: d.rec, Explanation: Explanation{TermScore: map[string]float64{}}}
				scores[key] = h
			}
			h.Explanation.TermScore[t] = s
		}
	}
	hits := make([]Hit, 0, len(scores))
	for _, h := range scores {
		// Sum in sorted term order so incremental and rebuilt indexes agree bit for bit.
		for _, t := range terms {
			h.Score += h.Explanation.TermScore[t]
		}
		h.Explanation.BM25 = h.Score
		hits = append(hits, *h)
	}
	sortHits(hits)
	for i := range hits {
		hits[i].Explanation.BM25Rank = i + 1
	}
	return hits
}

func (ix *Index) dense(qv []float64, f Filter) ([]Hit, error) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	if ix.dim != 0 && len(qv) != ix.dim {
		return nil, fmt.Errorf("embed query: vector has dimension %d, index has %d", len(qv), ix.dim)
	}
	hits := make([]Hit, 0, len(ix.docs))
	for key, d := range ix.docs {
		if d.vec == nil || !f.match(d.rec) {
			continue
		}
		var cos float64
		for i := range qv {
			cos += qv[i] * d.vec[i]
		}
		c := cos
		hits = append(hits, Hit{Key: key, Record: d.rec, Score: cos, Explanation: Explanation{Cosine: &c}})
	}
	sortHits(hits)
	for i := range hits {
		hits[i].Explanation.DenseRank = i + 1
	}
	return hits, nil
}

// fuse combines two rankings by RRF(d) = Σ_r 1/(RRFK + rank_r(d)).
func fuse(lists ...[]Hit) []Hit {
	merged := map[string]*Hit{}
	for _, list := range lists {
		for i, h := range list {
			m := merged[h.Key]
			if m == nil {
				m = &Hit{Key: h.Key, Record: h.Record}
				merged[h.Key] = m
			}
			e := &m.Explanation
			if h.Explanation.BM25Rank > 0 {
				e.BM25, e.TermScore, e.BM25Rank = h.Explanation.BM25, h.Explanation.TermScore, h.Explanation.BM25Rank
			}
			if h.Explanation.DenseRank > 0 {
				e.Cosine, e.DenseRank = h.Explanation.Cosine, h.Explanation.DenseRank
			}
			e.RRF += 1 / float64(RRFK+i+1)
		}
	}
	hits := make([]Hit, 0, len(merged))
	for _, m := range merged {
		m.Score = m.Explanation.RRF
		hits = append(hits, *m)
	}
	sortHits(hits)
	return hits
}

func sortHits(hits []Hit) {
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].Key < hits[j].Key
	})
}

func uniqueSorted(terms []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, t := range terms {
		if !seen[t] {
			seen[t] = true
			out = append(out, t)
		}
	}
	sort.Strings(out)
	return out
}
