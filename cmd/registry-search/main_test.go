package main

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
)

type brokenWriter struct{ http.ResponseWriter }

func (brokenWriter) Write([]byte) (int, error) { return 0, errors.New("client disconnected") }

// A failed response write must end only that request, not the server process.
func TestFailedResponseWriteReturns(t *testing.T) {
	w := brokenWriter{httptest.NewRecorder()}
	respond(w, httptest.NewRequest("GET", "/search?q=x", nil), map[string]string{"result": "ok"})
}
