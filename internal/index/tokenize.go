package index

import (
	"strings"
	"unicode"

	"github.com/Shengboj0324/lfx-meshery-registry-retrieval/internal/registry"
)

var stopwords = map[string]bool{
	"a": true, "an": true, "and": true, "are": true, "as": true, "at": true, "be": true, "by": true,
	"for": true, "from": true, "in": true, "is": true, "it": true, "of": true, "on": true, "or": true,
	"that": true, "the": true, "this": true, "to": true, "with": true, "which": true, "will": true,
	"can": true, "if": true, "not": true, "i": true, "my": true, "me": true,
}

// Tokenize lowercases s, splits it on non-alphanumerics and camelCase boundaries
// (keeping the whole camelCase word too), drops stopwords and strips a plural "s".
//
//	"HorizontalPodAutoscaler pods" → [horizontalpodautoscaler horizontal pod autoscaler pod]
func Tokenize(s string) []string {
	var out []string
	for _, raw := range strings.FieldsFunc(s, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }) {
		parts := registry.SplitCamel(raw)
		if len(parts) > 1 {
			out = appendTerm(out, raw)
		}
		for _, p := range parts {
			out = appendTerm(out, p)
		}
	}
	return out
}

func appendTerm(out []string, w string) []string {
	w = strings.ToLower(w)
	if len(w) < 2 || stopwords[w] {
		return out
	}
	return append(out, stem(w))
}

// stem removes a plural "s": pods → pod, metrics → metric; ingress, status, analysis stay.
func stem(w string) string {
	if len(w) > 3 && strings.HasSuffix(w, "s") && !strings.HasSuffix(w, "ss") &&
		!strings.HasSuffix(w, "us") && !strings.HasSuffix(w, "is") {
		return w[:len(w)-1]
	}
	return w
}
