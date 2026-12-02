package search

import (
	"fmt"
	"path/filepath"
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
