package main

import (
	"database/sql"
	"os"
	"path/filepath"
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

func TestAllChoosesLiveCopyBeforeIntersectingTerms(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	st := fixtureStore(t)
	writeCopy := func(file, body string) string {
		t.Helper()
		path := claudeTranscript(t, file, claudeUser("same-id", body))
		if err := st.ReplaceFile(store.FileUpdate{Path: path, Source: "claude",
			Chunks: []store.Chunk{{Source: "claude", SessionID: "same-id", Text: body}}}, false); err != nil {
			t.Fatal(err)
		}
		return path
	}
	gone := writeCopy("gone-copy", "periwinkle periwinkle archived")
	live := writeCopy("live-copy", "look through this surviving transcript for a periwinkle example")
	out, notes, code := recallCLI(t, "periwinkle", "--all")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 || hits[0].Path != gone {
		t.Fatalf("fixture should rank the soon-to-be-deleted path first: %d, %s\n%s", code, out, notes)
	}
	if err := os.Remove(gone); err != nil {
		t.Fatal(err)
	}
	out, notes, code = recallCLI(t, "periwinkle", "--all")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 || hits[0].Path != live {
		t.Fatalf("expected surviving duplicate: %d, %s\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "periwinkle archived", "--all")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 0 {
		t.Fatalf("term on a deleted copy should not contribute: %d, %s\n%s", code, out, notes)
	}
}

func TestSearchHonorsAnEmptyCurrentRegistryTitle(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := filepath.Join(home, ".codex", "sessions", "fixture")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "rollout-fixture.jsonl")
	const transcript = `{"type":"session_meta","payload":{"id":"legacy-codex","cwd":"/tmp/fixture","source":"cli"}}
{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"[Pasted text #1 +10 lines]"}]}}
{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"The salvia answer."}]}}
`
	if err := os.WriteFile(path, []byte(transcript), 0o600); err != nil {
		t.Fatal(err)
	}
	st := fixtureStore(t)
	u := store.FileUpdate{Path: path, Source: "codex", EmbedModel: "m", Chunks: []store.Chunk{
		{Source: "codex", SessionID: "legacy-codex", Title: "[Pasted text #1 +10 lines]", Text: "The salvia answer.", Embedding: []float32{1}},
	}}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	out, notes, code := recallCLI(t, "list")
	if rows := readJSON[[]store.SessionMeta](t, out); code != 0 || len(rows) != 1 || rows[0].Title != "" {
		t.Fatalf("registry should remove the pasted title: %d, %s\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "salvia", "--mode", "lexical")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 || hits[0].Title != "" {
		t.Fatalf("search should use the empty registry title: %d, %s\n%s", code, out, notes)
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

func TestSearchHidesTheCallingSessionUnlessIncludeSelf(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	st := fixtureStore(t)
	for _, id := range []string{"self-session", "other-session"} {
		path := claudeTranscript(t, id, claudeUser(id, "find the marigold discussion"))
		if err := st.ReplaceFile(store.FileUpdate{Path: path, Source: "claude",
			Chunks: []store.Chunk{{Source: "claude", SessionID: id, Text: "find the marigold discussion"}}}, false); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("CLAUDE_CODE_SESSION_ID", "self-session")
	for _, flags := range [][]string{{"--mode", "lexical"}, {"--all"}} {
		out, notes, code := recallCLI(t, append([]string{"marigold"}, flags...)...)
		hits := readJSON[[]search.Result](t, out)
		if code != 0 || len(hits) != 1 || hits[0].SessionID != "other-session" {
			t.Errorf("search %v should hide the calling session: code %d, %s\n%s", flags, code, out, notes)
		}
		out, notes, code = recallCLI(t, append([]string{"marigold", "--include-self"}, flags...)...)
		if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 2 {
			t.Errorf("search %v --include-self should keep both: code %d, %s\n%s", flags, code, out, notes)
		}
	}
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	out, notes, code := recallCLI(t, "marigold", "--mode", "lexical")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 2 {
		t.Errorf("outside Claude Code nothing is hidden: code %d, %s\n%s", code, out, notes)
	}
}
