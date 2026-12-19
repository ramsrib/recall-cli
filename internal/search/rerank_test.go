package search

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/store"
)

func TestHTTPReranker(t *testing.T) {
	long := strings.Repeat("猫", 1600)
	rows := []store.Row{
		{ID: 1, Title: "title", Text: long + "extra"},
		{ID: 2, Text: "body"},
		{ID: 3, Text: "another body"},
		{ID: 4, Text: "unscored"},
		{ID: 5, Text: "outside the rerank window"},
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/rerank" || r.Header.Get("Content-Type") != "application/json" {
			t.Errorf("unexpected request: %s %s %v", r.Method, r.URL.Path, r.Header)
		}
		var body rerankRequest
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			http.Error(w, "invalid body", http.StatusBadRequest)
			return
		}
		if body.Model != "cross-encoder" || body.Query != "find" || body.TopN != 4 ||
			!slices.Equal(body.Documents, []string{"title\n" + long, "body", "another body", "unscored"}) {
			t.Error("request did not contain the expected model, query, top_n and documents")
		}
		_, _ = io.WriteString(w, `{"results":[
			{"index":0,"relevance_score":0,"score":0.99},
			{"index":1,"score":0.1},
			{"index":1,"score":0.9},
			{"index":-1,"score":1},
			{"index":4,"score":1},
			{"index":999,"score":1},
			{"score":1},
			{"index":2},
			{"index":2,"relevance_score":0.7}
		]}`)
	}))
	defer server.Close()

	rr := HTTPReranker{Host: server.URL + "/", Model: "cross-encoder", TopN: 4}
	out, scores, err := rr.Rerank("find", rows)
	if err != nil {
		t.Fatal(err)
	}
	var ids []int64
	for _, row := range out {
		ids = append(ids, row.ID)
	}
	if !slices.Equal(ids, []int64{3, 2, 1, 4, 5}) || !slices.Equal(scores, []float64{0.7, 0.1, 0}) {
		t.Fatalf("order = %v, scores = %v", ids, scores)
	}
}

func TestHTTPRerankerDefaultWindowAndProtocolFailure(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model     *string  `json:"model"`
			Documents []string `json:"documents"`
			TopN      int      `json:"top_n"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body.Model != nil || len(body.Documents) != 25 || body.TopN != 25 {
			t.Errorf("unexpected default request: %+v", body)
		}
		_, _ = io.WriteString(w, `{"unexpected":[]}`)
	}))
	defer server.Close()

	rr := HTTPReranker{Host: server.URL}
	_, _, err := rr.Rerank("find", make([]store.Row, 30))
	var rerankErr *RerankError
	if !errors.As(err, &rerankErr) || !strings.Contains(err.Error(), "missing results") {
		t.Fatalf("expected a rerank error, got %v", err)
	}
}

func TestHTTPRerankerNormalizesHost(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/rerank" {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		_, _ = io.WriteString(w, `{"results":[{"index":0,"score":0}]}`)
	}))
	defer server.Close()

	bare := strings.TrimPrefix(server.URL, "http://")
	for _, host := range []string{bare, strings.Replace(bare, "127.0.0.1", "localhost", 1),
		bare + "/v1/", server.URL + "/v1", server.URL + "/v1/rerank/"} {
		t.Run(host, func(t *testing.T) {
			rr := HTTPReranker{Host: host}
			rows, scores, err := rr.Rerank("find", []store.Row{{ID: 1}})
			if err != nil || len(rows) != 1 || rows[0].ID != 1 || !slices.Equal(scores, []float64{0}) {
				t.Fatalf("normalizing %q: rows = %+v, scores = %v, err = %v", host, rows, scores, err)
			}
		})
	}
}

func TestHTTPRerankerRejectsResponsesWithoutUsableScores(t *testing.T) {
	for _, tc := range []struct {
		name, response string
	}{
		{"empty", `{"results":[]}`},
		{"unscored", `{"results":[{"index":0}]}`},
		{"out of range", `{"results":[{"index":1,"relevance_score":0.9}]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_, _ = io.WriteString(w, tc.response)
			}))
			defer server.Close()

			rr := HTTPReranker{Host: server.URL}
			_, _, err := rr.Rerank("find", []store.Row{{ID: 1}})
			var rerankErr *RerankError
			if !errors.As(err, &rerankErr) || !strings.Contains(err.Error(), "no usable scored results") {
				t.Fatalf("expected rerank error, got %v", err)
			}
		})
	}
}

func TestCosineBytesMatchesCosine(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 12))
	for _, n := range []int{0, 1, 2, 3, 4, 5, 6, 7, 9, 512, 1024, 1027} {
		q, v := make([]float32, n), make([]float32, n)
		raw := make([]byte, n*4)
		var normSquared float64
		for i := range q {
			q[i] = rng.Float32()*4 - 2
			v[i] = rng.Float32()*4 - 2
			normSquared += float64(q[i]) * float64(q[i])
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v[i]))
		}
		norm := math.Sqrt(normSquared)
		if got, want := cosineBytes(q, norm, raw), cosine(q, v); got != want {
			t.Errorf("length %d: got %g; want %g", n, got, want)
		}
		if got := cosineBytes(q, norm, append(raw, 0)); got != 0 {
			t.Errorf("length %d with trailing byte: got %g", n, got)
		}
	}
	q := []float32{1, 0}
	raw := make([]byte, 8)
	if got := cosineBytes(q, 1, raw); got != 0 {
		t.Errorf("zero vector: got %g", got)
	}
	binary.LittleEndian.PutUint32(raw, math.Float32bits(1))
	if got := cosineBytes([]float32{0, 0}, 0, raw); got != 0 {
		t.Errorf("zero query: got %g", got)
	}
	if allocs := testing.AllocsPerRun(100, func() { cosineBytes(q, 1, raw) }); allocs != 0 {
		t.Errorf("cosineBytes allocations: %g", allocs)
	}
}

func TestHybridHydratesLateAgreeingChunkAfterFusion(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"embeddings":[[1,0]]}`)
	}))
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)
	st, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	path := filepath.Join(t.TempDir(), "session.jsonl")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	const semanticOnly = 220
	const strongLexical = 10
	u := store.FileUpdate{Path: path, EmbedModel: "fixture", Source: "claude"}
	for i := range semanticOnly {
		u.Chunks = append(u.Chunks, store.Chunk{Source: "claude", SessionID: fmt.Sprint(i), Title: "Other",
			Text: "unrelated body", Embedding: []float32{1, 0}})
	}
	for i := range strongLexical {
		u.Chunks = append(u.Chunks, store.Chunk{Source: "claude", SessionID: fmt.Sprintf("lex-%d", i), Title: "Other",
			Text: "orchid"})
	}
	u.Chunks = append(u.Chunks,
		store.Chunk{Source: "claude", SessionID: "target", Title: "Semantic title", Text: "orchid semantic representative",
			Project: "test-project", Role: "assistant", Embedding: []float32{0, 1}})
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	hits, err := Run(st, embed.New("fixture"), "orchid tulip", ModeHybrid, store.Filter{}, 20, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, hit := range hits {
		if hit.SessionID != "target" {
			continue
		}
		want := 1/(rrfK+semanticOnly+1) + lexicalWeight[relaxedMatch]/(rrfK+strongLexical+1)
		if hit.Score != want || hit.Title != "Semantic title" || hit.Project != "test-project" ||
			hit.Role != "assistant" || hit.Snippet != "orchid semantic representative" || hit.Path != path {
			t.Fatalf("hydrated hybrid hit = %+v; want score %g and the semantic chunk", hit, want)
		}
		return
	}
	t.Fatal("session outside the first 200 semantic hits was lost during fusion")
}

// The target never matches the query text, so only the semantic scan finds it,
// behind 220 better chunks. Its row must be loaded before the reranker reads it.
func TestHybridHydratesLateSemanticOnlySessionForReranker(t *testing.T) {
	ollama := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"embeddings":[[1,0]]}`)
	}))
	defer ollama.Close()
	t.Setenv("OLLAMA_HOST", ollama.URL)
	st, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	path := filepath.Join(t.TempDir(), "session.jsonl")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	const better = 220
	const targetDoc = "Garden notes\npruning the quiet hedge"
	u := store.FileUpdate{Path: path, EmbedModel: "fixture", Source: "claude"}
	for i := range better {
		u.Chunks = append(u.Chunks, store.Chunk{Source: "claude", SessionID: fmt.Sprint(i), Title: "Other",
			Text: "unrelated body", Embedding: []float32{1, 0}})
	}
	u.Chunks = append(u.Chunks,
		store.Chunk{Source: "claude", SessionID: "target", Title: "Garden notes", Text: "pruning the quiet hedge",
			Project: "test-project", Role: "assistant", Ts: 42, Embedding: []float32{0.6, 0.8}},
		store.Chunk{Source: "claude", SessionID: "lexical", Title: "Other", Text: "orchid"})
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	const query = "orchid tulip"
	lexical, err := Run(st, nil, query, ModeLexical, store.Filter{}, 500, nil)
	if err != nil || len(lexical) != 1 || lexical[0].SessionID != "lexical" {
		t.Fatalf("the target must not be a lexical hit: %+v (%v)", lexical, err)
	}

	reranker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body rerankRequest
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		at := slices.Index(body.Documents, targetDoc)
		if len(body.Documents) != better+2 || at < 200 || slices.Contains(body.Documents, "") {
			t.Errorf("target at %d of %d documents; want every row hydrated and the target past 200", at, len(body.Documents))
		}
		_, _ = fmt.Fprintf(w, `{"results":[{"index":%d,"relevance_score":0.97}]}`, at)
	}))
	defer reranker.Close()
	inner := HTTPReranker{Host: reranker.URL, TopN: 250}
	for _, tc := range []struct {
		name  string
		rr    Reranker
		score float64
	}{
		{"pure", inner, 0.97},
		// 222nd in retrieval, behind the 220 better chunks and the lexical hit.
		{"rrf", RRFBlendReranker{Inner: inner}, 1/(60.0+222) + 1/(60.0+1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hits, err := Run(st, embed.New("fixture"), query, ModeHybrid, store.Filter{}, 1, tc.rr)
			if err != nil || len(hits) != 1 {
				t.Fatalf("hits = %+v (%v)", hits, err)
			}
			hit := hits[0]
			if math.Abs(hit.Score-tc.score) > 1e-12 {
				t.Errorf("score = %g, want %g", hit.Score, tc.score)
			}
			if hit.SessionID != "target" || hit.Title != "Garden notes" || hit.Project != "test-project" ||
				hit.Role != "assistant" || hit.Ts != 42 || hit.Path != path || hit.Snippet != "pruning the quiet hedge" {
				t.Fatalf("top hit = %+v, want the hydrated semantic-only session", hit)
			}
		})
	}
}

// fakeReranker returns the rows with the given IDs first, scored, then the rest.
type fakeReranker struct {
	ids []int64
	err error
}

func (f fakeReranker) Rerank(_ string, rows []store.Row) ([]store.Row, []float64, error) {
	if f.err != nil {
		return nil, nil, f.err
	}
	var out, rest []store.Row
	for _, id := range f.ids {
		out = append(out, rows[slices.IndexFunc(rows, func(r store.Row) bool { return r.ID == id })])
	}
	for _, r := range rows {
		if !slices.Contains(f.ids, r.ID) {
			rest = append(rest, r)
		}
	}
	scores := make([]float64, len(out))
	for i := range scores {
		scores[i] = float64(-i) // only the order should matter
	}
	return append(out, rest...), scores, nil
}

func TestRRFBlendReranker(t *testing.T) {
	rr := func(rank int) float64 { return 1 / (60 + float64(rank)) }
	for _, tc := range []struct {
		name     string
		retrieve int // rows 1..retrieve, in retrieval order
		reranked []int64
		want     []int64
		scores   []float64
	}{
		{"a swap of neighbors keeps the retrieval order", 3, []int64{2, 1, 3}, []int64{1, 2, 3},
			[]float64{rr(1) + rr(2), rr(2) + rr(1), rr(3) + rr(3)}},
		{"a reversal ties end to end but not in the middle", 3, []int64{3, 2, 1}, []int64{1, 3, 2},
			[]float64{rr(1) + rr(3), rr(3) + rr(1), rr(2) + rr(2)}},
		{"a promotion passes a leader demoted further", 5, []int64{3, 2, 4, 5, 1}, []int64{3, 2, 1, 4, 5},
			[]float64{rr(3) + rr(1), rr(2) + rr(2), rr(1) + rr(5), rr(4) + rr(3), rr(5) + rr(4)}},
		{"a promotion does not pass a leader demoted by one", 3, []int64{3, 1, 2}, []int64{1, 3, 2},
			[]float64{rr(1) + rr(2), rr(3) + rr(1), rr(2) + rr(3)}},
		{"unscored rows keep only their retrieval score", 4, []int64{3}, []int64{3, 1, 2, 4},
			[]float64{rr(3) + rr(1), rr(1), rr(2), rr(4)}},
		{"no scores at all keeps the retrieval order", 2, nil, []int64{1, 2}, []float64{rr(1), rr(2)}},
		{"no rows", 0, nil, nil, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var rows []store.Row
			for i := range tc.retrieve {
				rows = append(rows, store.Row{ID: int64(i + 1)})
			}
			out, scores, err := RRFBlendReranker{Inner: fakeReranker{ids: tc.reranked}}.Rerank("q", rows)
			if err != nil {
				t.Fatal(err)
			}
			var ids []int64
			for _, r := range out {
				ids = append(ids, r.ID)
			}
			if !slices.Equal(ids, tc.want) || !slices.EqualFunc(scores, tc.scores, func(a, b float64) bool {
				return math.Abs(a-b) < 1e-12
			}) {
				t.Fatalf("order = %v, scores = %v; want %v, %v", ids, scores, tc.want, tc.scores)
			}
		})
	}

	failure := &RerankError{Err: errors.New("offline")}
	out, scores, err := RRFBlendReranker{Inner: fakeReranker{err: failure}}.Rerank("q", []store.Row{{ID: 1}})
	var rerankErr *RerankError
	if out != nil || scores != nil || !errors.As(err, &rerankErr) || rerankErr != failure {
		t.Fatalf("inner failure = %v, %v, %v; want the RerankError unchanged", out, scores, err)
	}

	if got := (RRFBlendReranker{Inner: HTTPReranker{TopN: 7}}).candidateLimit(); got != 7 {
		t.Errorf("blend window over a sized reranker = %d, want its 7", got)
	}
	if got := (RRFBlendReranker{Inner: fakeReranker{}}).candidateLimit(); got != rerankWindow {
		t.Errorf("blend window over an unsized reranker = %d, want %d", got, rerankWindow)
	}
}

func TestRerankRequestJSONKeys(t *testing.T) {
	for model, want := range map[string][]string{
		"m": {"documents", "model", "query", "top_n"},
		"":  {"documents", "query", "top_n"},
	} {
		var got []string
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]json.RawMessage
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Error(err)
			}
			got = slices.Sorted(maps.Keys(body))
			_, _ = io.WriteString(w, `{"results":[{"index":0,"score":1}]}`)
		}))
		_, _, err := HTTPReranker{Host: server.URL, Model: model}.Rerank("q", []store.Row{{ID: 1}})
		server.Close() // waits for the handler, so got is safe to read
		if err != nil || !slices.Equal(got, want) {
			t.Errorf("model %q: request keys = %v (%v), want %v", model, got, err, want)
		}
	}
}
