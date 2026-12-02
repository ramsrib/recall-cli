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

func TestSearchHidesOnlyTheCallingClaudeSession(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "shared-id")
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	st := fixtureStore(t)
	if err := st.SetMeta("embed_model", "fixture"); err != nil {
		t.Fatal(err)
	}
	const short, long = "marigold", "find the marigold discussion in this transcript"
	path := claudeTranscript(t, "same-file", claudeUser("other-session", short)+claudeUser("shared-id", long))
	for _, u := range []store.FileUpdate{
		{Path: path, Source: "claude", EmbedModel: "fixture", Chunks: []store.Chunk{
			{Source: "claude", SessionID: "other-session", Text: short, Embedding: []float32{1, 0}},
			{Source: "claude", SessionID: "shared-id", Text: long, Embedding: []float32{0, 1}},
		}},
		{Path: claudeTranscript(t, "codex-fixture", ""), Source: "codex", EmbedModel: "fixture", Chunks: []store.Chunk{
			{Source: "codex", SessionID: "shared-id", Text: short, Embedding: []float32{1, 0}},
		}},
	} {
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
	}
	modes := [][]string{{"--mode", "lexical"}, {"--mode", "hybrid"}, {"--mode", "semantic"}, {"--all"}}
	for _, flags := range modes {
		out, notes, code := recallCLI(t, append([]string{"marigold"}, flags...)...)
		hits := readJSON[[]search.Result](t, out)
		if code != 0 || len(hits) != 2 {
			t.Errorf("search %v should keep the other Claude session and Codex: code %d, %s\n%s", flags, code, out, notes)
		}
		for _, hit := range hits {
			if hit.Source == "claude" && hit.SessionID == "shared-id" {
				t.Errorf("search %v leaked the calling Claude session: %+v", flags, hit)
			}
		}
		out, notes, code = recallCLI(t, append([]string{"marigold", "--include-self"}, flags...)...)
		if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 3 {
			t.Errorf("search %v --include-self should keep all sessions: code %d, %s\n%s", flags, code, out, notes)
		}
	}
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	out, notes, code := recallCLI(t, "marigold", "--mode", "lexical")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 3 {
		t.Errorf("outside Claude Code all sessions should appear: code %d, %s\n%s", code, out, notes)
	}
}

func TestHybridCallerDoesNotFillLexicalCandidateWindow(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "caller")
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	st := fixtureStore(t)
	if err := st.SetMeta("embed_model", "fixture"); err != nil {
		t.Fatal(err)
	}
	add := func(id, text string, count int, vector []float32) {
		t.Helper()
		u := store.FileUpdate{Path: claudeTranscript(t, id, claudeUser(id, text)), Source: "claude", EmbedModel: "fixture"}
		for range count {
			u.Chunks = append(u.Chunks, store.Chunk{Source: "claude", SessionID: id, Text: text, Embedding: vector})
		}
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
	}
	add("caller", "lavender", 310, []float32{1, 0})
	add("keyword-only", "find the genuine lavender discussion", 1, nil)
	add("semantic-a", "unrelated content A", 1, []float32{1, 0})
	add("semantic-b", "unrelated content B", 1, []float32{1, 0})
	out, notes, code := recallCLI(t, "lavender", "--limit", "2")
	hits := readJSON[[]search.Result](t, out)
	for _, hit := range hits {
		if code == 0 && len(hits) == 2 && hit.SessionID == "keyword-only" {
			return
		}
	}
	t.Fatalf("hybrid search should retain the keyword-only result: %d, %s\n%s", code, out, notes)
}

func TestAllSerializesFilteredEmptyResultsAsArray(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	st := fixtureStore(t)
	path := claudeTranscript(t, "deleted", claudeUser("deleted", "bergenia"))
	if err := st.ReplaceFile(store.FileUpdate{Path: path, Source: "claude", Chunks: []store.Chunk{
		{Source: "claude", SessionID: "deleted", Text: "bergenia"},
	}}, false); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	out, notes, code := recallCLI(t, "bergenia", "--all")
	if code != 0 || out != "[]\n" {
		t.Fatalf("empty --all stdout: %d, %q\n%s", code, out, notes)
	}
}

func TestSemanticSearchSkipsLegacyEmptyVectorsBeforeLockedRepair(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	st := fixtureStore(t)
	const model = "legacy-model"
	if err := st.SetMeta("embed_model", model); err != nil {
		t.Fatal(err)
	}
	path := claudeTranscript(t, "legacy", claudeUser("legacy", "Legacy hellebore."))
	if err := st.ReplaceFile(store.FileUpdate{Path: path, Source: "claude", EmbedModel: model, Chunks: []store.Chunk{
		{Source: "claude", SessionID: "legacy", Text: "Legacy hellebore.", Embedding: []float32{1, 0}},
	}}, false); err != nil {
		t.Fatal(err)
	}
	db := rawIndexDB(t)
	if _, err := db.Exec("UPDATE chunks SET embedding=X''"); err != nil {
		t.Fatal(err)
	}
	out, notes, code := recallCLI(t, "unrelated", "--mode", "semantic")
	if code != 0 || out != "[]\n" || !strings.Contains(notes, "1 chunk not yet embedded") {
		t.Fatalf("semantic search before repair: %d, %q\n%s", code, out, notes)
	}
	var size int
	if err := db.QueryRow("SELECT length(embedding) FROM chunks").Scan(&size); err != nil || size != 0 {
		t.Fatalf("search should leave locked repair to the indexer: length %d (%v)", size, err)
	}
}
