// Package packer assembles registry context for an intent within a token budget.
//
// It returns similar records and the relationships the registry itself defines
// between them. It never infers a relationship from similarity, and it never
// claims the result is a valid design: validity is decided by Meshery's policy
// engine (POST /api/registry/relationships/evaluate).
package packer

import (
	"context"
	"encoding/json"
	"sort"

	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/index"
	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/registry"
)

const (
	// Candidates is how many hybrid hits are considered.
	Candidates = 20
	// SafetyMargin is added to every token estimate, per entry, for separators.
	SafetyMargin = 8
	// ValidateWith is where a design built from this context must be validated.
	ValidateWith = "POST /api/registry/relationships/evaluate"
)

// Tokens estimates tokens as ⌈bytes/4⌉ plus SafetyMargin. The unit is an
// estimate, not a model tokenizer; see the open question in meshery/meshery#19645.
func Tokens(s string) int { return (len(s)+3)/4 + SafetyMargin }

// EntryTokens is the estimated cost of an entry as serialized in the response:
// its key, form and score as well as its text.
func EntryTokens(e Entry) int {
	b, _ := json.Marshal(e)
	return Tokens(string(b))
}

// Entry is one record in the context.
type Entry struct {
	Key   string  `json:"key"`
	Form  string  `json:"form"` // "full" or "compact"
	Score float64 `json:"score"`
	Text  string  `json:"text"`
}

// Context is the packed result.
type Context struct {
	Intent        string       `json:"intent"`
	Method        index.Method `json:"method"`
	Budget        int          `json:"budget"`
	TokensUsed    int          `json:"tokensUsed"`
	Truncated     bool         `json:"truncated"`
	Records       []Entry      `json:"records"`
	Relationships []Entry      `json:"relationships"`
	Dropped       []string     `json:"dropped,omitempty"`
	Filters       index.Filter `json:"filters"`
	Validity      string       `json:"validity"`
	ValidateWith  string       `json:"validateWith"`
}

// Pack takes the hybrid top Candidates for intent (BM25 if the index has no
// embedder) and fills the budget greedily by score, using the compact form of a
// record when the full one does not fit. Registered relationships whose allow
// selectors name at least two packed component kinds are added as soon as both
// kinds are in.
func Pack(ctx context.Context, ix *index.Index, all []registry.Record, intent string, budget int, f index.Filter) (Context, error) {
	out := Context{Intent: intent, Budget: budget, Filters: f, Validity: "not-validated", ValidateWith: ValidateWith,
		Records: []Entry{}, Relationships: []Entry{}}
	out.Method = index.Hybrid
	hits, err := ix.Search(ctx, intent, out.Method, f, Candidates)
	if err != nil {
		out.Method = index.BM25
		if hits, err = ix.Search(ctx, intent, out.Method, f, Candidates); err != nil {
			return out, err
		}
	}

	var rels []registry.Record // registered relationships the filters admit, hit or not
	for _, r := range all {
		if f.AllowsRelationship(r) {
			rels = append(rels, r)
		}
	}
	sort.Slice(rels, func(i, j int) bool { return rels[i].Key < rels[j].Key })

	// Greedy by score. As soon as the packed components include two "model/Kind"
	// endpoints a registered relationship connects, that relationship is packed
	// next, so connections between selected records come before weaker records.
	packedRefs := map[string]bool{}
	added := map[string]bool{}
	place := func(rec registry.Record, score float64, isLink bool) bool {
		full := Entry{Key: rec.Key, Form: "full", Score: score, Text: rec.Text}
		compact := Entry{Key: rec.Key, Form: "compact", Score: score, Text: rec.Compact}
		var e Entry
		switch {
		case out.TokensUsed+EntryTokens(full) <= budget:
			e = full
		case out.TokensUsed+EntryTokens(compact) <= budget:
			e = compact
			out.Truncated = true
		default:
			out.Dropped = append(out.Dropped, rec.Key)
			out.Truncated = true
			return false
		}
		out.TokensUsed += EntryTokens(e)
		if isLink {
			out.Relationships = append(out.Relationships, e)
		} else {
			out.Records = append(out.Records, e)
		}
		return true
	}
	for _, h := range hits {
		if added[h.Key] {
			continue // a relationship already packed because it connects packed kinds
		}
		// Marked even when it does not fit: the budget only shrinks, so it never will.
		added[h.Key] = true
		if !place(h.Record, h.Score, false) || h.Record.Type != registry.Component {
			continue
		}
		packedRefs[h.Record.Model+"/"+h.Record.Kind] = true
		for _, r := range rels {
			if !added[r.Key] && countNamed(r, packedRefs) >= 2 {
				added[r.Key] = true
				place(r, 0, true)
			}
		}
	}
	return out, nil
}

// countNamed counts distinct packed "model/Kind" endpoints named on a
// relationship's from and to sides, requiring at least one on each side. It
// compares endpoint identities only; whether the selectors' match conditions
// hold for these records is for the policy engine to decide.
func countNamed(r registry.Record, refs map[string]bool) int {
	from, to := 0, 0
	named := map[string]bool{}
	for _, k := range r.FromRefs {
		if refs[k] {
			from++
			named[k] = true
		}
	}
	for _, k := range r.ToRefs {
		if refs[k] {
			to++
			named[k] = true
		}
	}
	if from == 0 || to == 0 {
		return 0
	}
	if len(named) == 1 { // e.g. Pod → Pod: one kind on both sides
		return 2
	}
	return len(named)
}
