package embed

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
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

func TestEmbeddingRequests(t *testing.T) {
	for _, tc := range []struct {
		spec, model string
		dims        int
		docs        []string
		query       string
	}{
		{"qwen3-embedding:4b@1024", "qwen3-embedding:4b", 1024, []string{"plain", "title: Known | text: body"}, "Instruct: " + qwenTask + "\nQuery: find"},
		{"qwen3-embedding:4b@512", "qwen3-embedding:4b", 512, []string{"plain", "title: Known | text: body"}, "Instruct: " + qwenTask + "\nQuery: find"},
		{"embeddinggemma-2:270m", "embeddinggemma-2:270m", 0, []string{"title: none | text: plain", "title: Known | text: body"}, "task: search result | query: find"},
		{"embeddinggemma-2:270m@512", "embeddinggemma-2:270m", 512, []string{"title: none | text: plain", "title: Known | text: body"}, "task: search result | query: find"},
		{"snowflake-arctic-embed2", "snowflake-arctic-embed2", 0, []string{"plain", "title: Known | text: body"}, "query: find"},
		{"bge-m3", "bge-m3", 0, []string{"search_document: plain", "search_document: title: Known | text: body"}, "search_query: find"},
	} {
		t.Run(tc.spec, func(t *testing.T) {
			length := max(tc.dims, 2)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost || r.URL.Path != "/api/embed" {
					t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
				}
				var body struct {
					Model      string   `json:"model"`
					Input      []string `json:"input"`
					Dimensions *int     `json:"dimensions"`
				}
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
					http.Error(w, "invalid body", http.StatusBadRequest)
					return
				}
				if body.Model != tc.model || (tc.dims == 0 && body.Dimensions != nil) ||
					(tc.dims > 0 && (body.Dimensions == nil || *body.Dimensions != tc.dims)) {
					t.Errorf("wrong model or dimensions: %+v", body)
				}
				want := tc.docs
				if len(body.Input) == 1 {
					want = []string{tc.query}
				}
				if !slices.Equal(body.Input, want) {
					t.Errorf("input = %q; want %q", body.Input, want)
				}
				vs := make([][]float32, len(body.Input))
				for i := range vs {
					vs[i] = make([]float32, length)
				}
				if len(vs) > 0 {
					vs[0][0], vs[0][1] = 3, -4
				}
				_ = json.NewEncoder(w).Encode(embedResp{Embeddings: vs})
			}))
			defer server.Close()
			t.Setenv("OLLAMA_HOST", server.URL)
			c := New(tc.spec)
			if c.Model != tc.spec || c.Validate() != nil {
				t.Fatalf("model = %s; validate = %v", c.Model, c.Validate())
			}
			docs, err := c.EmbedDocuments(context.Background(), []string{"plain", "title: Known | text: body"})
			if err != nil {
				t.Fatal(err)
			}
			q, err := c.EmbedQuery("find")
			if err != nil {
				t.Fatal(err)
			}
			for _, v := range [][]float32{docs[0], q} {
				if len(v) != length || v[0] != 0.6 || v[1] != -0.8 || math.Abs(math.Hypot(float64(v[0]), float64(v[1]))-1) > 1e-7 {
					t.Fatalf("vector not normalized: %v", v)
				}
			}
			if !slices.Equal(docs[1], make([]float32, length)) {
				t.Fatalf("zero embedding changed: %v", docs[1])
			}
		})
	}
}

func TestInvalidModelDimension(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "localhost")
	for _, spec := range []string{"something@0", "something@abc", "something@-8", "something@", "@512",
		"something@+1024", "something@01024", "something@1_024", "something@ 1024", "something@1024 ",
		"something@99999999999999999999999999999"} {
		c := New(spec)
		if err := c.ValidateModel(); err == nil {
			t.Errorf("ValidateModel accepted %q", spec)
		}
		if err := c.Validate(); err == nil {
			t.Errorf("Validate accepted %q", spec)
		}
		if _, err := c.EmbedQuery("query"); err == nil {
			t.Errorf("EmbedQuery accepted %q", spec)
		}
	}
	if model, dims, err := parseModelSpec("name@variant@1024"); err != nil || model != "name@variant" || dims != 1024 {
		t.Errorf("last @ split: %q %d %v", model, dims, err)
	}
}

func TestValidateModelIgnoresInvalidHost(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "ftp://localhost:11434")
	c := New("qwen3-embedding:0.6b@512")
	if err := c.ValidateModel(); err != nil {
		t.Fatal(err)
	}
	if err := c.Validate(); err == nil || !strings.Contains(err.Error(), "invalid OLLAMA_HOST") {
		t.Fatalf("expected invalid host error, got %v", err)
	}
}

func TestEmbedDimensionMismatch(t *testing.T) {
	const model = "qwen3-embedding:0.6b@4096"
	for _, size := range []int{1024, 0} {
		t.Run(fmt.Sprint(size), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body embedReq
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil || len(body.Input) == 0 {
					http.Error(w, "invalid body", http.StatusBadRequest)
					return
				}
				vs := make([][]float32, len(body.Input))
				for i := range vs {
					vs[i] = make([]float32, 4096)
				}
				vs[len(vs)-1] = make([]float32, size)
				_ = json.NewEncoder(w).Encode(embedResp{Embeddings: vs})
			}))
			defer server.Close()
			t.Setenv("OLLAMA_HOST", server.URL)
			c := New(model)
			want := fmt.Sprintf("embed dimension mismatch for %s: got %d want 4096", model, size)
			if vs, err := c.EmbedDocuments(context.Background(), []string{"first", "second"}); vs != nil || err == nil || err.Error() != want {
				t.Fatalf("EmbedDocuments returned %d vectors, error = %v; want %q", len(vs), err, want)
			}
			if v, err := c.EmbedQuery("query"); v != nil || err == nil || err.Error() != want {
				t.Fatalf("EmbedQuery returned %d dimensions, error = %v; want %q", len(v), err, want)
			}
		})
	}
}
