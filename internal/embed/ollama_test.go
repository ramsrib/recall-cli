package embed

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestBareOllamaHostDefaultsToPort11434(t *testing.T) {
	for host, want := range map[string]string{
		"127.0.0.1":           "http://127.0.0.1:11434",
		"localhost":           "http://localhost:11434",
		"[::1]":               "http://[::1]:11434",
		"::1":                 "http://[::1]:11434",
		"localhost:12345":     "http://localhost:12345",
		"https://example.org": "https://example.org",
	} {
		t.Setenv("OLLAMA_HOST", host)
		c := New(DefaultModel)
		if err := c.Validate(); err != nil || c.Host() != want || c.endpoint != want+"/api/embed" {
			t.Errorf("OLLAMA_HOST %q: host %q, endpoint %q, error %v; want %q", host, c.Host(), c.endpoint, err, want)
		}
	}
}

func TestModelAwareConditioning(t *testing.T) {
	qwen := New("qwen3-embedding:0.6b")
	if got := qwen.docInput("hello"); got != "hello" {
		t.Errorf("qwen docInput = %q, want bare text", got)
	}
	if got := qwen.queryInput("find bug"); !strings.HasPrefix(got, "Instruct: ") || !strings.HasSuffix(got, "\nQuery: find bug") {
		t.Errorf("qwen queryInput = %q", got)
	}

	bge := New("bge-m3")
	if got := bge.docInput("hello"); got != "search_document: hello" {
		t.Errorf("bge docInput = %q", got)
	}
	if got := bge.queryInput("find bug"); got != "search_query: find bug" {
		t.Errorf("bge queryInput = %q", got)
	}
}

func TestEmbedQueryTimesOutAndWrapsUnreachable(t *testing.T) {
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}))
	defer func() {
		close(release)
		server.Close()
	}()
	t.Setenv("OLLAMA_HOST", server.URL)
	c := New(DefaultModel)
	c.QueryTimeout = 50 * time.Millisecond

	_, err := c.EmbedQuery("slow query")
	var unreachable *UnreachableError
	if !errors.As(err, &unreachable) || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected UnreachableError(DeadlineExceeded), got %v", err)
	}
}

func TestEmbedDocumentsValidatesResponses(t *testing.T) {
	var respBody any
	status := http.StatusOK
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(status)
		_ = json.NewEncoder(w).Encode(respBody)
	}))
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)
	c := New(DefaultModel)

	respBody = map[string]any{"embeddings": [][]float32{{1, 2}}}
	if _, err := c.EmbedDocuments(context.Background(), []string{"a", "b"}); err == nil || !strings.Contains(err.Error(), "mismatch") {
		t.Fatalf("count mismatch err = %v", err)
	}

	respBody = map[string]any{"embeddings": [][]float32{{}}}
	if _, err := c.EmbedDocuments(context.Background(), []string{"a"}); err == nil || !strings.Contains(err.Error(), "empty") {
		t.Fatalf("empty embedding err = %v", err)
	}

	status = http.StatusNotFound
	respBody = map[string]any{"error": "model not found"}
	if _, err := c.EmbedDocuments(context.Background(), []string{"a"}); err == nil || !strings.Contains(err.Error(), "404") {
		t.Fatalf("404 err = %v", err)
	}
}
