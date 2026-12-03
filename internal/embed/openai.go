package embed

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"time"
)

// OpenAI calls an OpenAI-compatible POST {URL}/embeddings endpoint. Hosted
// embedding services and local servers (vLLM, llama.cpp, Ollama's /v1) speak
// the same request and response shape, so one client covers both.
type OpenAI struct {
	URL    string // base URL including the version, e.g. https://api.openai.com/v1
	Model  string
	APIKey string // sent as a bearer token; never part of the ID or of an error
	// Revision names the model weights, since a hosted model name need not
	// change when its weights do. It is part of the ID, so cached vectors
	// from other weights are never reused.
	Revision   string
	Dimensions int // optional: ask models that support it for shorter vectors
	// Optional task prefixes, as for Ollama.
	DocPrefix, QueryPrefix string
	BatchSize              int // inputs per request; 0 means 64
	Retries                int // further attempts after HTTP 429 or 5xx; 0 means 3
	Client                 *http.Client
}

func (o OpenAI) ID() string {
	host := o.URL
	if u, err := url.Parse(o.URL); err == nil && u.Host != "" {
		host = u.Host
	}
	id := fmt.Sprintf("openai:%s/%s", host, o.Model)
	if o.Revision != "" {
		id += "@" + o.Revision
	}
	if o.Dimensions > 0 {
		id += fmt.Sprintf("#%d", o.Dimensions)
	}
	return id
}

func (o OpenAI) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	batch := o.BatchSize
	if batch <= 0 {
		batch = 64
	}
	out := make([][]float32, 0, len(texts))
	for start := 0; start < len(texts); start += batch {
		end := min(start+batch, len(texts))
		in := make([]string, 0, end-start)
		for _, t := range texts[start:end] {
			in = append(in, o.DocPrefix+t)
		}
		vecs, err := o.call(ctx, in)
		if err != nil {
			return nil, err
		}
		out = append(out, vecs...)
	}
	return out, nil
}

func (o OpenAI) EmbedQuery(ctx context.Context, text string) ([]float32, error) {
	v, err := o.call(ctx, []string{o.QueryPrefix + text})
	if err != nil {
		return nil, err
	}
	return v[0], nil
}

type openAIResponse struct {
	Data []struct {
		Index     int       `json:"index"`
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

func (o OpenAI) call(ctx context.Context, input []string) ([][]float32, error) {
	req := map[string]any{"model": o.Model, "input": input, "encoding_format": "float"}
	if o.Dimensions > 0 {
		req["dimensions"] = o.Dimensions
	}
	body, _ := json.Marshal(req)
	retries := o.Retries
	if retries <= 0 {
		retries = 3
	}
	client := o.Client
	if client == nil {
		client = &http.Client{Timeout: 2 * time.Minute}
	}
	for attempt := 0; ; attempt++ {
		vecs, wait, err := o.post(ctx, client, body, len(input))
		if err == nil || wait < 0 || attempt == retries {
			return vecs, err
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(wait):
		}
	}
}

// post makes one request. A non-negative wait means the error is worth
// retrying after that long (HTTP 429 or 5xx).
func (o OpenAI) post(ctx context.Context, client *http.Client, body []byte, n int) ([][]float32, time.Duration, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, o.URL+"/embeddings", bytes.NewReader(body))
	if err != nil {
		return nil, -1, err
	}
	req.Header.Set("Content-Type", "application/json")
	if o.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+o.APIKey)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, -1, fmt.Errorf("embeddings %s: %w", o.Model, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return nil, -1, fmt.Errorf("embeddings %s: %w", o.Model, err)
	}
	var out openAIResponse
	decodeErr := json.Unmarshal(raw, &out)
	if resp.StatusCode != http.StatusOK {
		msg := resp.Status
		if decodeErr == nil && out.Error != nil {
			msg += ": " + out.Error.Message
		}
		wait := time.Duration(-1)
		if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500 {
			wait = time.Second
			if s, err := strconv.Atoi(resp.Header.Get("Retry-After")); err == nil && s >= 0 {
				wait = time.Duration(min(s, 60)) * time.Second
			}
		}
		return nil, wait, fmt.Errorf("embeddings %s: %s", o.Model, msg)
	}
	if decodeErr != nil {
		return nil, -1, fmt.Errorf("embeddings %s: %w", o.Model, decodeErr)
	}
	if len(out.Data) != n {
		return nil, -1, fmt.Errorf("embeddings %s: %d embeddings for %d inputs", o.Model, len(out.Data), n)
	}
	// The response order is given by index, which servers need not sort.
	sort.Slice(out.Data, func(i, j int) bool { return out.Data[i].Index < out.Data[j].Index })
	vecs := make([][]float32, n)
	for i, d := range out.Data {
		if d.Index != i || len(d.Embedding) == 0 {
			return nil, -1, fmt.Errorf("embeddings %s: missing embedding %d", o.Model, i)
		}
		vecs[i] = d.Embedding
	}
	return vecs, -1, nil
}
