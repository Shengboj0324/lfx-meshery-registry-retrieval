// Package registry reads Meshery model definitions from disk and turns each
// component and relationship into a Record with a stable key and searchable text.
//
// Layout read: models/{model}/{version}/v1.0.0/{model.json,components/*.json,relationships/*.json}.
package registry

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Entity types.
const (
	Model        = "model"
	Component    = "component"
	Relationship = "relationship"
)

// Record is one indexable registry entity.
//
// Key is stable across restarts, unlike the random UUIDs Meshery assigns on
// registration:
//
//	component:{model}@{modelVersion}/{kind}@{apiVersion}
//	relationship:{model}@{modelVersion}/{kind}.{type}.{subType}/{sha256(canonical selectors)[:12]}
type Record struct {
	Key          string   `json:"key"`
	Type         string   `json:"type"`
	Model        string   `json:"model"`
	ModelVersion string   `json:"modelVersion"`
	Kind         string   `json:"kind"`                  // component kind, or relationship kind (edge, hierarchical)
	DisplayName  string   `json:"displayName,omitempty"` // components: the name Meshery's search matches
	APIVersion   string   `json:"apiVersion,omitempty"`  // components only
	IsList       bool     `json:"isList,omitempty"`      // e.g. PodList: a collection type, rarely what a design needs
	RelType      string   `json:"relType,omitempty"`     // binding, non-binding, parent, sibling
	RelSubType   string   `json:"relSubType,omitempty"`  // reference, network, mount, ...
	FromKinds    []string `json:"fromKinds,omitempty"`   // relationships: kinds on the "from" side of allow selectors
	ToKinds      []string `json:"toKinds,omitempty"`
	// FromRefs and ToRefs qualify each endpoint kind with the model its selector
	// names, as "model/Kind" (e.g. "kubernetes/ServiceAccount" in a
	// kube-prometheus-stack relationship).
	FromRefs []string `json:"fromRefs,omitempty"`
	ToRefs   []string `json:"toRefs,omitempty"`
	Text     string   `json:"text"`    // projection used for ranking (see ProjectionVersion)
	Compact  string   `json:"compact"` // short form used when the context budget is tight
	Source   string   `json:"source"`  // file path relative to the corpus root
}

// ProjectionVersion identifies how Text is built; it is part of every content hash.
const ProjectionVersion = "p1"

// LoadModel reads every component and relationship of one model version.
func LoadModel(root, model, version string) ([]Record, error) {
	dir := filepath.Join(root, "models", model, version, "v1.0.0")
	var out []Record
	for _, sub := range []string{"components", "relationships"} {
		files, err := filepath.Glob(filepath.Join(dir, sub, "*.json"))
		if err != nil {
			return nil, err
		}
		sort.Strings(files)
		for _, f := range files {
			raw, err := os.ReadFile(f)
			if err != nil {
				return nil, err
			}
			rel, _ := filepath.Rel(root, f)
			var r Record
			if sub == "components" {
				r, err = parseComponent(raw, model, version)
			} else {
				r, err = parseRelationship(raw, model, version)
			}
			if err != nil {
				return nil, fmt.Errorf("%s: %w", rel, err)
			}
			r.Source = rel
			out = append(out, r)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no definitions under %s", dir)
	}
	m, err := modelRecord(root, dir, model, version, out)
	if err != nil {
		return nil, err
	}
	return append([]Record{m}, out...), nil
}

type modelFile struct {
	DisplayName string `json:"displayName"`
	Category    struct {
		Name string `json:"name"`
	} `json:"category"`
	SubCategory string `json:"subCategory"`
}

// modelRecord describes a model version by its names, category and the
// component kinds it defines; model.json itself carries no description.
func modelRecord(root, dir, model, version string, defs []Record) (Record, error) {
	path := filepath.Join(dir, "model.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		return Record{}, err
	}
	var mf modelFile
	if err := json.Unmarshal(raw, &mf); err != nil {
		return Record{}, fmt.Errorf("%s: %w", path, err)
	}
	var kinds []string
	rels := 0
	for _, d := range defs {
		switch {
		case d.Type == Relationship:
			rels++
		case !d.IsList:
			kinds = append(kinds, d.Kind)
		}
	}
	sort.Strings(kinds)
	rel, _ := filepath.Rel(root, path)
	return Record{
		Key:          fmt.Sprintf("model:%s@%s", model, version),
		Type:         Model,
		Model:        model,
		ModelVersion: version,
		Kind:         model,
		DisplayName:  mf.DisplayName,
		Text: fmt.Sprintf("Model %s (%s) %s. Category %s / %s. Defines %d components: %s. %d relationships.",
			mf.DisplayName, model, version, mf.Category.Name, mf.SubCategory, len(kinds),
			strings.Join(kinds, ", "), rels),
		Compact: fmt.Sprintf("Model %s@%s (%s): %d components, %d relationships", model, version,
			mf.Category.Name, len(kinds), rels),
		Source: rel,
	}, nil
}

// LoadCorpus reads every model@version listed, in order.
func LoadCorpus(root string, modelVersions []string) ([]Record, error) {
	var all []Record
	for _, mv := range modelVersions {
		model, version, ok := strings.Cut(mv, "@")
		if !ok {
			return nil, fmt.Errorf("want model@version, got %q", mv)
		}
		recs, err := LoadModel(root, model, version)
		if err != nil {
			return nil, err
		}
		all = append(all, recs...)
	}
	return all, nil
}

// ReadCorpusList reads model@version lines, ignoring blanks and # comments.
func ReadCorpusList(path string) ([]string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if line != "" && !strings.HasPrefix(line, "#") {
			out = append(out, line)
		}
	}
	return out, nil
}

type componentFile struct {
	DisplayName string `json:"displayName"`
	Description string `json:"description"`
	Model       struct {
		Category struct {
			Name string `json:"name"`
		} `json:"category"`
		SubCategory string `json:"subCategory"`
	} `json:"model"`
	Component struct {
		Version string `json:"version"`
		Kind    string `json:"kind"`
		Schema  string `json:"schema"`
	} `json:"component"`
}

func parseComponent(raw []byte, model, version string) (Record, error) {
	var c componentFile
	if err := json.Unmarshal(raw, &c); err != nil {
		return Record{}, err
	}
	kind, api := c.Component.Kind, c.Component.Version
	if kind == "" || api == "" {
		return Record{}, fmt.Errorf("component without kind or apiVersion")
	}
	var schema map[string]any
	if c.Component.Schema != "" {
		if err := json.Unmarshal([]byte(c.Component.Schema), &schema); err != nil {
			return Record{}, fmt.Errorf("schema: %w", err)
		}
	}
	desc := firstNonEmpty(c.Description, str(schema["description"]))
	r := Record{
		Key:          fmt.Sprintf("component:%s@%s/%s@%s", model, version, kind, api),
		Type:         Component,
		Model:        model,
		ModelVersion: version,
		Kind:         kind,
		DisplayName:  c.DisplayName,
		APIVersion:   api,
		IsList:       strings.HasSuffix(kind, "List") && kind != "List",
	}
	words := strings.Join(SplitCamel(kind), " ")
	var b strings.Builder
	fmt.Fprintf(&b, "%s %s (%s). Model %s %s. Category %s / %s.\n", kind, api, words, model, version,
		c.Model.Category.Name, c.Model.SubCategory)
	if desc != "" {
		fmt.Fprintf(&b, "%s\n", firstSentences(desc, 3))
	}
	if fields := schemaFields(schema); len(fields) > 0 {
		fmt.Fprintf(&b, "Fields: %s\n", strings.Join(fields, "; "))
	}
	r.Text = b.String()
	r.Compact = fmt.Sprintf("%s %s (%s@%s): %s", kind, api, model, version, firstSentences(desc, 1))
	return r, nil
}

// schemaFields lists spec (or top-level) field names two levels deep, each with
// the first sentence of its description.
func schemaFields(schema map[string]any) []string {
	props := properties(schema)
	if spec, ok := props["spec"].(map[string]any); ok {
		if inner := properties(spec); len(inner) > 0 {
			props = inner
		}
	}
	var out []string
	for _, name := range sortedKeys(props) {
		field, _ := props[name].(map[string]any)
		entry := name
		if d := firstSentences(str(resolve(field)["description"]), 1); d != "" {
			entry += ": " + d
		}
		var subs []string
		for _, sub := range sortedKeys(properties(field)) {
			subs = append(subs, sub)
		}
		if len(subs) > 0 {
			entry += " [" + strings.Join(subs, ", ") + "]"
		}
		out = append(out, entry)
	}
	return out
}

// properties returns the properties of a schema node, looking through allOf.
func properties(node map[string]any) map[string]any {
	n := resolve(node)
	p, _ := n["properties"].(map[string]any)
	return p
}

// resolve merges a node with the members of its allOf, which Kubernetes schemas use for references.
func resolve(node map[string]any) map[string]any {
	all, ok := node["allOf"].([]any)
	if !ok {
		return node
	}
	merged := map[string]any{}
	for _, m := range all {
		if mm, ok := m.(map[string]any); ok {
			for k, v := range mm {
				merged[k] = v
			}
		}
	}
	for k, v := range node {
		if k != "allOf" {
			merged[k] = v
		}
	}
	return merged
}

type relationshipFile struct {
	Kind     string `json:"kind"`
	Type     string `json:"type"`
	SubType  string `json:"subType"`
	Metadata struct {
		Description string `json:"description"`
	} `json:"metadata"`
	Selectors []struct {
		Allow struct {
			From []selector `json:"from"`
			To   []selector `json:"to"`
		} `json:"allow"`
		Deny struct {
			From []selector `json:"from"`
			To   []selector `json:"to"`
		} `json:"deny"`
	} `json:"selectors"`
}

type selector struct {
	Kind  string `json:"kind"`
	Model struct {
		Name string `json:"name"`
	} `json:"model"`
	Patch struct {
		MutatorRef [][]string `json:"mutatorRef"`
		MutatedRef [][]string `json:"mutatedRef"`
	} `json:"patch"`
}

func parseRelationship(raw []byte, model, version string) (Record, error) {
	var rel relationshipFile
	if err := json.Unmarshal(raw, &rel); err != nil {
		return Record{}, err
	}
	// Type and subtype come from the content: some file names disagree with it
	// (files named edge-binding-* that declare type non-binding).
	if rel.Kind == "" || rel.Type == "" {
		return Record{}, fmt.Errorf("relationship without kind or type")
	}
	from, to := map[string]bool{}, map[string]bool{}
	fromRefs, toRefs := map[string]bool{}, map[string]bool{}
	ref := func(sel selector) string {
		m := sel.Model.Name
		if m == "" {
			m = model
		}
		return m + "/" + sel.Kind
	}
	var clauses []string
	for _, s := range rel.Selectors {
		for _, f := range s.Allow.From {
			from[f.Kind] = true
			fromRefs[ref(f)] = true
		}
		for _, t := range s.Allow.To {
			to[t.Kind] = true
			toRefs[ref(t)] = true
		}
		clauses = append(clauses, describeSelector(s.Allow.From, s.Allow.To))
	}
	canonical, _ := json.Marshal(rel.Selectors) // field order fixed by the struct
	sum := sha256.Sum256(canonical)
	r := Record{
		Key: fmt.Sprintf("relationship:%s@%s/%s.%s.%s/%s", model, version, rel.Kind, rel.Type, rel.SubType,
			hex.EncodeToString(sum[:])[:12]),
		Type:         Relationship,
		Model:        model,
		ModelVersion: version,
		Kind:         rel.Kind,
		RelType:      rel.Type,
		RelSubType:   rel.SubType,
		FromKinds:    sortedSet(from),
		ToKinds:      sortedSet(to),
		FromRefs:     sortedSet(fromRefs),
		ToRefs:       sortedSet(toRefs),
	}
	head := fmt.Sprintf("%s/%s/%s relationship in %s %s", rel.Kind, rel.Type, rel.SubType, model, version)
	r.Text = head + ": " + strings.Join(clauses, "; ") + "."
	if rel.Metadata.Description != "" {
		r.Text += " " + firstSentences(rel.Metadata.Description, 2)
	}
	r.Compact = fmt.Sprintf("%s/%s/%s: %s → %s", rel.Kind, rel.Type, rel.SubType,
		strings.Join(r.FromKinds, ","), strings.Join(r.ToKinds, ","))
	return r, nil
}

func describeSelector(from, to []selector) string {
	var parts []string
	for _, f := range from {
		for _, t := range to {
			p := fmt.Sprintf("allows %s → %s", f.Kind, t.Kind)
			if src, dst := refs(f.Patch.MutatorRef), refs(t.Patch.MutatedRef); src != "" || dst != "" {
				p += fmt.Sprintf(" (patches %s → %s)", orDash(src), orDash(dst))
			}
			parts = append(parts, p)
		}
	}
	return strings.Join(parts, ", ")
}

func refs(paths [][]string) string {
	var out []string
	for _, p := range paths {
		out = append(out, strings.Join(p, "."))
	}
	return strings.Join(out, ", ")
}

// SplitCamel splits "HorizontalPodAutoscaler" into [Horizontal Pod Autoscaler]
// and keeps acronyms together ("CSIDriver" → [CSI Driver]).
func SplitCamel(s string) []string {
	var words []string
	runes := []rune(s)
	start := 0
	for i := 1; i < len(runes); i++ {
		lower := func(r rune) bool { return r >= 'a' && r <= 'z' }
		upper := func(r rune) bool { return r >= 'A' && r <= 'Z' }
		if upper(runes[i]) && (lower(runes[i-1]) || (i+1 < len(runes) && lower(runes[i+1]) && upper(runes[i-1]))) {
			words = append(words, string(runes[start:i]))
			start = i
		}
	}
	return append(words, string(runes[start:]))
}

// firstSentences returns at most n sentences, collapsed to one line.
func firstSentences(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	count := 0
	for i := 0; i < len(s); i++ {
		if s[i] == '.' && (i+1 == len(s) || s[i+1] == ' ') {
			count++
			if count == n {
				return s[:i+1]
			}
		}
	}
	return s
}

func str(v any) string {
	s, _ := v.(string)
	return s
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

func sortedKeys(m map[string]any) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func sortedSet(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		if k != "" {
			out = append(out, k)
		}
	}
	sort.Strings(out)
	return out
}
