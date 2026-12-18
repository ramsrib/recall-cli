package search

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ramsrib/recall-cli/internal/store"
)

func TestAllChecksPathsOnlyForSessionsMatchingEveryTerm(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	st, err := store.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	u := store.FileUpdate{Path: "/fixture.jsonl", Source: "claude", Chunks: []store.Chunk{
		{Source: "claude", SessionID: "survivor", Text: "common rare", Title: "Survivor"},
	}}
	for i := range 1500 {
		u.Chunks = append(u.Chunks, store.Chunk{
			Source: "claude", SessionID: fmt.Sprintf("common-%d", i), Text: "common",
		})
	}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	checks := 0
	hits, err := runAll(st, "common rare", store.Filter{ExcludeExec: true}, 10, func(r store.Row) bool {
		checks++
		if r.SessionID != "survivor" {
			t.Errorf("filesystem check for non-survivor %q", r.SessionID)
		}
		return true
	})
	if err != nil || len(hits) != 1 || hits[0].SessionID != "survivor" || checks == 0 {
		t.Fatalf("intersection results = %+v, checks = %d, err = %v", hits, checks, err)
	}
}

func TestRunRejectsUnknownMode(t *testing.T) {
	st, err := store.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	if _, err := Run(st, nil, "hello", Mode("bogus"), store.Filter{}, 10, nil); err == nil {
		t.Fatal("expected error for unknown search mode")
	}
}

func TestRunSupportsLimitAboveRerankWindow(t *testing.T) {
	dir := t.TempDir()
	st, err := store.Open(filepath.Join(dir, "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	for i := range 60 {
		id := fmt.Sprintf("sess-%02d", i)
		path := filepath.Join(dir, id+".jsonl")
		if err := os.WriteFile(path, []byte("{}\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := st.ReplaceFile(store.FileUpdate{
			Path: path, Source: "claude",
			Chunks: []store.Chunk{{Source: "claude", SessionID: id, Title: id, Text: "hibiscus topic"}},
		}, false); err != nil {
			t.Fatal(err)
		}
		if err := st.UpsertSession(store.SessionRow{
			Path: path, Source: "claude", SessionID: id, Title: id, Mode: "interactive",
		}); err != nil {
			t.Fatal(err)
		}
	}

	hits, err := Run(st, nil, "hibiscus", ModeLexical, store.Filter{ExcludeExec: true}, 60, nil)
	if err != nil || len(hits) != 60 {
		t.Fatalf("got %d hits (err=%v), want 60", len(hits), err)
	}
}

type reverseReranker struct{}

func (reverseReranker) Rerank(_ string, rows []store.Row) ([]store.Row, []float64, error) {
	out := slices.Clone(rows)
	slices.Reverse(out)
	scores := make([]float64, len(out))
	for i := range scores {
		scores[i] = float64(len(out)-i) * 10
	}
	return out, scores, nil
}

func TestSearchMathHelpersAndCustomReranker(t *testing.T) {
	if got := cosine([]float32{1, 0}, []float32{1, 0}); math.Abs(float64(got-1)) > 1e-6 {
		t.Errorf("cosine identical = %v", got)
	}
	if got := cosine([]float32{1, 0}, []float32{0, 1}); got != 0 {
		t.Errorf("cosine orthogonal = %v", got)
	}
	if got := cosine([]float32{1}, []float32{1, 2}); got != 0 {
		t.Errorf("cosine mismatched len = %v", got)
	}
	if got := buildMatch("fix pyexpat, linking!"); got != `"fix" OR "pyexpat" OR "linking"` {
		t.Errorf("buildMatch = %q", got)
	}
	if got := snippet("  hello\n\tworld  ", 5); got != "hello…" {
		t.Errorf("snippet = %q", got)
	}
	scores := rrf([]int64{10, 20}, []int64{20, 30}, 60)
	if !(scores[20] > scores[10] && scores[10] > scores[30]) {
		t.Errorf("unexpected rrf scores = %v", scores)
	}

	dir := t.TempDir()
	st, err := store.Open(filepath.Join(dir, "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	for _, id := range []string{"first", "second"} {
		path := filepath.Join(dir, id+".jsonl")
		if err := os.WriteFile(path, []byte("{}\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := st.ReplaceFile(store.FileUpdate{
			Path: path, Source: "claude",
			Chunks: []store.Chunk{{Source: "claude", SessionID: id, Title: id, Text: "camellia"}},
		}, false); err != nil {
			t.Fatal(err)
		}
	}
	base, err := Run(st, nil, "camellia", ModeLexical, store.Filter{}, 10, nil)
	if err != nil || len(base) != 2 {
		t.Fatalf("base = %+v (%v)", base, err)
	}
	reranked, err := Run(st, nil, "camellia", ModeLexical, store.Filter{}, 10, reverseReranker{})
	if err != nil || len(reranked) != 2 || reranked[0].SessionID != base[1].SessionID || reranked[0].Score != 20 {
		t.Fatalf("reranked = %+v (%v)", reranked, err)
	}
}
