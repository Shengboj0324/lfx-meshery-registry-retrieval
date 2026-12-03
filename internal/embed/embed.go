// Package embed provides embedders for dense retrieval: Ollama and
// OpenAI-compatible (hosted or local) clients, a deterministic hashing
// embedder for tests, and a file cache in front of any of them.
package embed

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"math"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"time"
)

// Hashing is a deterministic bag-of-words embedder (feature hashing of lowercase
// words into Dim buckets). It has no semantics beyond shared words; it exists so
// tests and CI can exercise the dense path without a model.
type Hashing struct{ Dim int }

func (h Hashing) ID() string { return fmt.Sprintf("hashing-%d", h.Dim) }

func (h Hashing) EmbedDocuments(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, t := range texts {
		out[i] = h.embed(t)
	}
	return out, nil
}

func (h Hashing) EmbedQuery(_ context.Context, text string) ([]float32, error) {
	return h.embed(text), nil
}

func (h Hashing) embed(text string) []float32 {
	v := make([]float32, h.Dim)
	for _, w := range strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !(r >= 'a' && r <= 'z' || r >= '0' && r <= '9')
	}) {
		f := fnv.New64a()
		f.Write([]byte(w))
		x := f.Sum64()
		sign := float32(1)
		if x>>63 == 1 {
			sign = -1
		}
		v[x%uint64(h.Dim)] += sign
	}
	return v
}

// Ollama calls a local Ollama server's /api/embed.
type Ollama struct {
	URL    string // e.g. http://localhost:11434
	Model  string // e.g. all-minilm
	Digest string // model digest, part of ID so cached vectors never outlive the weights
	// Optional task prefixes some models are trained with (nomic-embed-text:
	// "search_document: " and "search_query: ").
	DocPrefix, QueryPrefix string
	Client                 *http.Client
}

func (o Ollama) ID() string {
	d := o.Digest
	if len(d) > 12 {
		d = d[:12]
	}
	return fmt.Sprintf("ollama:%s@%s", o.Model, d)
}

func (o Ollama) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	in := make([]string, len(texts))
	for i, t := range texts {
		in[i] = o.DocPrefix + t
	}
	var out [][]float32
	for start := 0; start < len(in); start += 32 {
		end := min(start+32, len(in))
		vecs, err := o.call(ctx, in[start:end])
		if err != nil {
			return nil, err
		}
		out = append(out, vecs...)
	}
	return out, nil
}

func (o Ollama) EmbedQuery(ctx context.Context, text string) ([]float32, error) {
	v, err := o.call(ctx, []string{o.QueryPrefix + text})
	if err != nil {
		return nil, err
	}
	return v[0], nil
}

func (o Ollama) call(ctx context.Context, input []string) ([][]float32, error) {
	body, _ := json.Marshal(map[string]any{"model": o.Model, "input": input, "truncate": true})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, o.URL+"/api/embed", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	client := o.Client
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Minute}
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var out struct {
		Embeddings [][]float32 `json:"embeddings"`
		Error      string      `json:"error"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, fmt.Errorf("ollama %s: %w", resp.Status, err)
	}
	if out.Error != "" || len(out.Embeddings) != len(input) {
		return nil, fmt.Errorf("ollama %s: %q (%d embeddings for %d inputs)", resp.Status, out.Error, len(out.Embeddings), len(input))
	}
	return out.Embeddings, nil
}

// OllamaDigest returns the digest of a pulled model.
func OllamaDigest(ctx context.Context, url, model string) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url+"/api/tags", nil)
	if err != nil {
		return "", err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	var tags struct {
		Models []struct {
			Name   string `json:"name"`
			Digest string `json:"digest"`
		} `json:"models"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&tags); err != nil {
		return "", err
	}
	for _, m := range tags.Models {
		if m.Name == model || m.Name == model+":latest" {
			return m.Digest, nil
		}
	}
	return "", fmt.Errorf("model %q not pulled", model)
}

// Cached serves vectors from a gzip JSON file keyed by sha256(embedder ID ‖ role ‖ text)
// and calls the inner embedder only for misses. With Inner nil it serves the
// file alone, so an evaluation can be repeated without the model.
type Cached struct {
	Inner interface {
		EmbedDocuments(context.Context, []string) ([][]float32, error)
		EmbedQuery(context.Context, string) ([]float32, error)
	}
	EmbedderID string
	mu         sync.Mutex
	vectors    map[string][]float32
	Misses     int
}

// NewCached loads path if it exists.
func NewCached(inner interface {
	EmbedDocuments(context.Context, []string) ([][]float32, error)
	EmbedQuery(context.Context, string) ([]float32, error)
}, embedderID, path string) (*Cached, error) {
	c := &Cached{Inner: inner, EmbedderID: embedderID, vectors: map[string][]float32{}}
	raw, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return c, nil
	}
	if err != nil {
		return nil, err
	}
	zr, err := gzip.NewReader(bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	var file cacheFile
	if err := json.NewDecoder(zr).Decode(&file); err != nil {
		return nil, err
	}
	if file.Embedder != embedderID {
		return nil, fmt.Errorf("cache %s holds %s, not %s", path, file.Embedder, embedderID)
	}
	for k, b64 := range file.Vectors {
		buf, err := base64.StdEncoding.DecodeString(b64)
		if err != nil {
			return nil, err
		}
		v := make([]float32, len(buf)/4)
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4:]))
		}
		c.vectors[k] = v
	}
	return c, nil
}

type cacheFile struct {
	Embedder string            `json:"embedder"`
	Vectors  map[string]string `json:"vectors"` // key → base64 little-endian float32
}

func (c *Cached) ID() string { return c.EmbedderID }

func (c *Cached) key(role, text string) string {
	s := sha256.Sum256([]byte(c.EmbedderID + "\x00" + role + "\x00" + text))
	return hex.EncodeToString(s[:16])
}

func (c *Cached) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	var missIdx []int
	var missText []string
	c.mu.Lock()
	for i, t := range texts {
		if v, ok := c.vectors[c.key("doc", t)]; ok {
			out[i] = v
		} else {
			missIdx, missText = append(missIdx, i), append(missText, t)
		}
	}
	c.mu.Unlock()
	if len(missText) > 0 {
		if c.Inner == nil {
			return nil, fmt.Errorf("%d documents not in the %s cache and no model configured", len(missText), c.EmbedderID)
		}
		vecs, err := c.Inner.EmbedDocuments(ctx, missText)
		if err != nil {
			return nil, err
		}
		c.mu.Lock()
		for j, i := range missIdx {
			out[i] = vecs[j]
			c.vectors[c.key("doc", missText[j])] = vecs[j]
		}
		c.Misses += len(missText)
		c.mu.Unlock()
	}
	return out, nil
}

func (c *Cached) EmbedQuery(ctx context.Context, text string) ([]float32, error) {
	k := c.key("query", text)
	c.mu.Lock()
	v, ok := c.vectors[k]
	c.mu.Unlock()
	if ok {
		return v, nil
	}
	if c.Inner == nil {
		return nil, fmt.Errorf("query %q not in the %s cache and no model configured", text, c.EmbedderID)
	}
	v, err := c.Inner.EmbedQuery(ctx, text)
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	c.vectors[k] = v
	c.Misses++
	c.mu.Unlock()
	return v, nil
}

// Save writes the cache deterministically (sorted keys, fixed gzip header).
func (c *Cached) Save(path string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	keys := make([]string, 0, len(c.vectors))
	for k := range c.vectors {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	file := cacheFile{Embedder: c.EmbedderID, Vectors: map[string]string{}}
	for _, k := range keys {
		v := c.vectors[k]
		buf := make([]byte, 4*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(x))
		}
		file.Vectors[k] = base64.StdEncoding.EncodeToString(buf)
	}
	var out bytes.Buffer
	zw, _ := gzip.NewWriterLevel(&out, gzip.BestCompression)
	if err := json.NewEncoder(zw).Encode(file); err != nil {
		return err
	}
	if err := zw.Close(); err != nil {
		return err
	}
	return os.WriteFile(path, out.Bytes(), 0o644)
}
