// Package index ranks registry records for a query with BM25, dense embeddings,
// or both fused by reciprocal rank, and keeps itself consistent as records are
// upserted, deleted or reconciled against the registry.
package index

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"sync"

	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/registry"
)

// BM25 parameters, and how many times a component's kind terms are repeated in
// its document (a simple field weight).
const (
	K1         = 1.2
	B          = 0.75
	KindWeight = 3
	RRFK       = 60
)

// Embedder turns text into vectors. Implementations must be deterministic for a
// given ID: the ID is part of every content hash.
type Embedder interface {
	ID() string
	EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error)
	EmbedQuery(ctx context.Context, text string) ([]float32, error)
}

type doc struct {
	rec    registry.Record
	hash   string
	tf     map[string]int
	length int
	vec    []float64 // L2-normalised; nil without an embedder
}

// Index is safe for concurrent use. Writes (Upsert, Delete, Reconcile) are
// serialised by wmu, which is held while embedding; mu guards the data and is
// held for writing only while a prepared change is applied.
type Index struct {
	wmu      sync.Mutex
	mu       sync.RWMutex
	dim      int // length of every indexed vector; 0 when there are none
	embedder Embedder
	docs     map[string]*doc
	postings map[string]map[string]int // term → key → term frequency
	totalLen int
}

// New returns an empty index. A nil embedder disables dense and hybrid search.
func New(e Embedder) *Index {
	return &Index{embedder: e, docs: map[string]*doc{}, postings: map[string]map[string]int{}}
}

// Len is the number of indexed records.
func (ix *Index) Len() int {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return len(ix.docs)
}

// Get returns the indexed record for key.
func (ix *Index) Get(key string) (registry.Record, bool) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	d, ok := ix.docs[key]
	if !ok {
		return registry.Record{}, false
	}
	return d.rec, true
}

// ContentHash identifies everything a record's index entries and search results
// are derived from: the projection version, the embedder, and every field of the
// record (text, filter metadata, display name, endpoints, compact form, source).
//
//	sha256(projection ‖ embedder ‖ JSON(record))
func ContentHash(r registry.Record, embedderID string) string {
	body, _ := json.Marshal(r) // field order is fixed by the struct
	h := sha256.New()
	h.Write([]byte(registry.ProjectionVersion + "\x00" + embedderID + "\x00"))
	h.Write(body)
	return hex.EncodeToString(h.Sum(nil))
}

func (ix *Index) embedderID() string {
	if ix.embedder == nil {
		return "none"
	}
	return ix.embedder.ID()
}

// Upsert adds or replaces records and returns how many changed. A record whose
// content hash is unchanged is skipped, so it is not re-embedded.
func (ix *Index) Upsert(ctx context.Context, recs ...registry.Record) (int, error) {
	ix.wmu.Lock()
	defer ix.wmu.Unlock()
	p, err := ix.prepare(ctx, recs)
	if err != nil {
		return 0, err
	}
	ix.mu.Lock()
	defer ix.mu.Unlock()
	ix.apply(p)
	return len(p.recs), nil
}

// prepared holds the changed records of a write, embedded but not yet applied.
type prepared struct {
	recs   []registry.Record
	hashes []string
	vecs   [][]float32
}

// prepare selects the records whose content hash changed and embeds them. The
// caller holds wmu, so no other write can change the index before apply.
func (ix *Index) prepare(ctx context.Context, recs []registry.Record) (prepared, error) {
	var p prepared
	ix.mu.RLock()
	for _, r := range recs {
		h := ContentHash(r, ix.embedderID())
		if d, ok := ix.docs[r.Key]; ok && d.hash == h {
			continue
		}
		p.recs = append(p.recs, r)
		p.hashes = append(p.hashes, h)
	}
	ix.mu.RUnlock()
	if len(p.recs) == 0 || ix.embedder == nil {
		return p, nil
	}
	texts := make([]string, len(p.recs))
	for i, r := range p.recs {
		texts[i] = r.Text
	}
	vecs, err := ix.embedder.EmbedDocuments(ctx, texts)
	if err != nil {
		return p, fmt.Errorf("embed: %w", err)
	}
	if len(vecs) != len(texts) {
		return p, fmt.Errorf("embed: %d vectors for %d documents", len(vecs), len(texts))
	}
	dim := ix.dimension()
	for i, v := range vecs {
		if dim == 0 {
			dim = len(v)
		}
		if len(v) == 0 || len(v) != dim {
			return p, fmt.Errorf("embed: vector for %q has dimension %d, want %d", p.recs[i].Key, len(v), dim)
		}
	}
	p.vecs = vecs
	return p, nil
}

// dimension is the length of the indexed vectors, or 0 if there are none.
func (ix *Index) dimension() int {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return ix.dim
}

// apply writes prepared records; the caller holds mu for writing.
func (ix *Index) apply(p prepared) {
	for i, r := range p.recs {
		ix.remove(r.Key)
		d := &doc{rec: r, hash: p.hashes[i], tf: map[string]int{}}
		for _, t := range documentTerms(r) {
			d.tf[t]++
			d.length++
		}
		if p.vecs != nil {
			d.vec = normalise(p.vecs[i])
			ix.dim = len(d.vec)
		}
		ix.docs[r.Key] = d
		ix.totalLen += d.length
		for t, n := range d.tf {
			if ix.postings[t] == nil {
				ix.postings[t] = map[string]int{}
			}
			ix.postings[t][r.Key] = n
		}
	}
}

// Delete removes records and every posting and vector derived from them.
func (ix *Index) Delete(keys ...string) int {
	ix.wmu.Lock()
	defer ix.wmu.Unlock()
	ix.mu.Lock()
	defer ix.mu.Unlock()
	return ix.removeAll(keys)
}

func (ix *Index) removeAll(keys []string) int {
	n := 0
	for _, k := range keys {
		if ix.remove(k) {
			n++
		}
	}
	if len(ix.docs) == 0 {
		ix.dim = 0
	}
	return n
}

func (ix *Index) remove(key string) bool {
	d, ok := ix.docs[key]
	if !ok {
		return false
	}
	for t := range d.tf {
		delete(ix.postings[t], key)
		if len(ix.postings[t]) == 0 {
			delete(ix.postings, t)
		}
	}
	ix.totalLen -= d.length
	delete(ix.docs, key)
	return true
}

// Diff is what Reconcile changed.
type Diff struct {
	Added, Updated, Deleted, Unchanged []string
}

// Reconcile makes the index hold exactly recs: new keys are added, keys whose
// content hash changed are replaced, and keys absent from recs are deleted.
//
// Writes are serialised, and the deletions and upserts are applied under one
// lock, so concurrent Reconcile calls behave as if run one after the other and
// a search sees the index before or after a reconcile, never in between. On an
// embedding error nothing is changed.
func (ix *Index) Reconcile(ctx context.Context, recs []registry.Record) (Diff, error) {
	ix.wmu.Lock()
	defer ix.wmu.Unlock()
	var diff Diff
	want := map[string]bool{}
	ix.mu.RLock()
	for _, r := range recs {
		want[r.Key] = true
		d, ok := ix.docs[r.Key]
		switch {
		case !ok:
			diff.Added = append(diff.Added, r.Key)
		case d.hash != ContentHash(r, ix.embedderID()):
			diff.Updated = append(diff.Updated, r.Key)
		default:
			diff.Unchanged = append(diff.Unchanged, r.Key)
		}
	}
	for k := range ix.docs {
		if !want[k] {
			diff.Deleted = append(diff.Deleted, k)
		}
	}
	ix.mu.RUnlock()
	sort.Strings(diff.Deleted)
	p, err := ix.prepare(ctx, recs)
	if err != nil {
		return diff, err
	}
	ix.mu.Lock()
	defer ix.mu.Unlock()
	ix.removeAll(diff.Deleted)
	ix.apply(p)
	return diff, nil
}

// documentTerms is the BM25 document of a record: its text, with the kind
// repeated KindWeight times for components.
func documentTerms(r registry.Record) []string {
	terms := Tokenize(r.Text)
	if r.Type == registry.Component {
		kind := Tokenize(r.Kind)
		for i := 1; i < KindWeight; i++ {
			terms = append(terms, kind...)
		}
	}
	return terms
}

func normalise(v []float32) []float64 {
	out := make([]float64, len(v))
	var sum float64
	for i, x := range v {
		out[i] = float64(x)
		sum += float64(x) * float64(x)
	}
	if n := math.Sqrt(sum); n > 0 {
		for i := range out {
			out[i] /= n
		}
	}
	return out
}
