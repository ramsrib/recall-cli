package main

import (
	"database/sql"
	"os"
	"strings"
	"testing"

	"github.com/ramsrib/recall-cli/internal/search"
	"github.com/ramsrib/recall-cli/internal/store"
)

func TestSearchDropsMissingTranscriptsBeforeLimit(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	test := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", test.URL)
	st := fixtureStore(t)
	if err := st.SetMeta("embed_model", "fixture"); err != nil {
		t.Fatal(err)
	}
	add := func(id, text string, count int) string {
		t.Helper()
		path := claudeTranscript(t, id, claudeUser(id, text))
		u := store.FileUpdate{Path: path, Source: "claude", EmbedModel: "fixture"}
		for range count {
			u.Chunks = append(u.Chunks, store.Chunk{
				Source: "claude", SessionID: id, Title: text, Text: text, Embedding: []float32{1, 0},
			})
		}
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
		return path
	}
	gone := add("gone", "jade lily", 325)
	add("keep-one", "searchable jade lily prompt with other words", 1)
	add("keep-two", "another searchable jade lily prompt with other words", 1)
	if err := os.Remove(gone); err != nil {
		t.Fatal(err)
	}

	for _, flags := range [][]string{
		{"--mode", "lexical"}, {"--mode", "hybrid"}, {"--mode", "semantic"}, {"--all"},
		{"--mode", "lexical", "--include-exec"}, {"--all", "--include-exec"},
	} {
		out, notes, code := recallCLI(t, append([]string{"jade lily", "--limit", "2"}, flags...)...)
		hits := readJSON[[]search.Result](t, out)
		if code != 0 || len(hits) != 2 || hits[0].SessionID == "gone" || hits[1].SessionID == "gone" {
			t.Errorf("search %v: code %d, %s\n%s", flags, code, out, notes)
		}
	}
	if files, _, err := st.Counts(); err != nil || files != 3 {
		t.Fatalf("search modified the index: %d files (%v)", files, err)
	}
}

func TestExistingUntitledSessionSearchListAndRegistry(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	path := claudeTranscript(t, "old", claudeUser("old", "<command-name>/clear</command-name>")+
		claudeUser("old", "<system-reminder>ignore this</system-reminder> Track  the snowdrop\n\nrollout.")+
		claudeUser("old", "Find the orchid decision."))
	st := fixtureStore(t)
	if err := st.ReplaceFile(store.FileUpdate{Path: path, Source: "claude", EmbedModel: "fixture",
		Chunks: []store.Chunk{{Source: "claude", SessionID: "old", Text: "Find the orchid decision.", Embedding: []float32{0, 1}}}}, false); err != nil {
		t.Fatal(err)
	}
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.UpsertSession(store.SessionRow{
		Path: path, Source: "claude", SessionID: "old", Title: "old injected title",
		MtimeNs: fi.ModTime().UnixNano(), Size: fi.Size(),
	}); err != nil {
		t.Fatal(err)
	}
	dbPath, err := store.DefaultPath()
	if err != nil {
		t.Fatal(err)
	}
	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	agyExec(t, db, "UPDATE sessions SET title_version=0")
	db.Close()
	t.Setenv("OLLAMA_HOST", closedOllama(t))

	const title = "Track the snowdrop rollout."
	out, notes, code := recallCLI(t, "orchid", "--mode", "lexical", "--pretty")
	if code != 0 || !strings.Contains(out, title) {
		t.Fatalf("search before registry refresh: code %d, %s\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "list")
	rows := readJSON[[]store.SessionMeta](t, out)
	if code != 0 || len(rows) != 1 || rows[0].Title != title {
		t.Fatalf("list after registry refresh: code %d, %s\n%s", code, out, notes)
	}
	if got, ok := st.SessionTitle(path); !ok || got != title {
		t.Fatalf("registry title = %q (%v)", got, ok)
	}
	if chunks, err := st.Candidates(store.Filter{}, "fixture"); err != nil || len(chunks) != 1 || chunks[0].Embedding[1] != 1 {
		t.Fatalf("original vectors changed: %+v (%v)", chunks, err)
	}
}
