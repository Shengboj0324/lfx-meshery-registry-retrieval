package embed

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestOpenAIRequestOrderAndID(t *testing.T) {
	var got []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/embeddings" || r.Header.Get("Authorization") != "Bearer k" {
			t.Errorf("request %s, auth %q", r.URL.Path, r.Header.Get("Authorization"))
		}
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		got = append(got, req)
		in := req["input"].([]any)
		// Answer in reverse order: the client must order by index.
		data := make([]map[string]any, 0, len(in))
		for i := len(in) - 1; i >= 0; i-- {
			data = append(data, map[string]any{"index": i, "embedding": []float32{float32(len(in[i].(string))), 1}})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
	}))
	defer srv.Close()

	o := OpenAI{URL: srv.URL + "/v1", Model: "m", APIKey: "k", Revision: "2026-01", Dimensions: 2,
		DocPrefix: "d: ", BatchSize: 2}
	vecs, err := o.EmbedDocuments(context.Background(), []string{"a", "bb", "ccc"})
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{4, 5, 6} { // "d: " + text
		if vecs[i][0] != want {
			t.Errorf("vector %d = %v, want first component %v", i, vecs[i], want)
		}
	}
	if len(got) != 2 || got[0]["model"] != "m" || got[0]["dimensions"] != float64(2) {
		t.Errorf("requests %v: want two batches for model m with dimensions 2", got)
	}
	host := strings.TrimPrefix(srv.URL, "http://")
	if id := o.ID(); id != "openai:"+host+"/m@2026-01#2" {
		t.Errorf("ID %q", id)
	}
}

func TestOpenAIRetriesRateLimitsOnly(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch calls.Add(1) {
		case 1:
			w.Header().Set("Retry-After", "0")
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"message":"slow down"}}`))
		default:
			_, _ = w.Write([]byte(`{"data":[{"index":0,"embedding":[1,0]}]}`))
		}
	}))
	defer srv.Close()
	o := OpenAI{URL: srv.URL, Model: "m", APIKey: "secret-key"}
	if _, err := o.EmbedQuery(context.Background(), "q"); err != nil || calls.Load() != 2 {
		t.Fatalf("err %v after %d calls; want success on the second", err, calls.Load())
	}

	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":{"message":"invalid key"}}`))
	}))
	defer bad.Close()
	calls.Store(0)
	o.URL = bad.URL
	_, err := o.EmbedQuery(context.Background(), "q")
	if err == nil || calls.Load() != 1 || !strings.Contains(err.Error(), "invalid key") {
		t.Fatalf("err %v after %d calls; want one call and the server's message", err, calls.Load())
	}
	if strings.Contains(err.Error(), "secret-key") {
		t.Fatal("the API key appears in the error")
	}
}

func TestOpenAIRejectsShortResponses(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"data":[{"index":0,"embedding":[1]}]}`))
	}))
	defer srv.Close()
	_, err := OpenAI{URL: srv.URL, Model: "m"}.EmbedDocuments(context.Background(), []string{"a", "b"})
	if err == nil {
		t.Fatal("one embedding for two inputs must be an error")
	}
}
