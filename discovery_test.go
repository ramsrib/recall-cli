package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ramsrib/recall-cli/internal/adapter"
	"github.com/ramsrib/recall-cli/internal/search"
	"github.com/ramsrib/recall-cli/internal/store"
)

func TestBadAgyDatabaseDoesNotBlockOtherSources(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	dir := filepath.Join(home, ".gemini", "antigravity-cli")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	db := filepath.Join(dir, "conversation_summaries.db")
	if err := os.WriteFile(db, nil, 0o600); err != nil { // no tables
		t.Fatal(err)
	}
	st := fixtureStore(t)
	if err := st.ReplaceFile(store.FileUpdate{Path: db + "#kept", Source: adapter.SourceAgy,
		Chunks: []store.Chunk{{Source: adapter.SourceAgy, SessionID: "kept", Text: "Indexed earlier."}}}, false); err != nil {
		t.Fatal(err)
	}
	claudeTranscript(t, "healthy", claudeUser("healthy", "A narwhal question."))

	out, notes, code := runRecall(t, "resume", "healthy")
	if code != 0 || !strings.Contains(out, "--resume healthy") {
		t.Fatalf("resume: code %d, %s\n%s", code, out, notes)
	}
	out, notes, code = runRecall(t, "list")
	if rows := readJSON[[]store.SessionMeta](t, out); code != 0 || len(rows) != 1 || !strings.Contains(notes, "agy: read Antigravity") {
		t.Fatalf("list: code %d, %s\n%s", code, out, notes)
	}
	if _, notes, code = runRecall(t, "resume", "missing"); code != 1 || !strings.Contains(notes, "agy: read Antigravity") {
		t.Fatalf("a missing session should mention the unreadable source: code %d\n%s", code, notes)
	}
	out, notes, code = runRecall(t, "index")
	run := readJSON[store.IndexRun](t, out)
	if code != 1 || run.New != 1 || run.Deleted != 0 || !strings.Contains(run.Error, "incomplete discovery: agy") {
		t.Fatalf("index: code %d, %s\n%s", code, out, notes)
	}
	out, notes, _ = runRecall(t, "narwhal", "--mode", "lexical")
	if hits := readJSON[[]search.Result](t, out); len(hits) != 1 || hits[0].SessionID != "healthy" {
		t.Fatalf("search: %s\n%s", out, notes)
	}
}

func TestSymlinkedRootsKeepTheirSessions(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	claudePath := claudeTranscript(t, "moved", claudeUser("moved", "Still here after the move."))
	rollout := filepath.Join(home, ".codex", "sessions", "2026", "rollout-moved.jsonl")
	note := filepath.Join(home, ".codex", "memories", "note.md")
	for path, text := range map[string]string{
		rollout: `{"type":"session_meta","payload":{"id":"codex-moved","cwd":"/tmp/fixture"}}` + "\n",
		note:    "A curated note.",
	} {
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if out, notes, code := runRecall(t, "index"); code != 0 || readJSON[store.IndexRun](t, out).New != 3 {
		t.Fatalf("first index: code %d, %s\n%s", code, out, notes)
	}
	for i, root := range []string{".claude/projects", ".codex/sessions", ".codex/memories"} {
		target := filepath.Join(home, "synced", string(rune('a'+i)))
		if err := os.MkdirAll(filepath.Dir(target), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := errors.Join(os.Rename(filepath.Join(home, root), target), os.Symlink(target, filepath.Join(home, root))); err != nil {
			t.Fatal(err)
		}
	}
	out, notes, code := runRecall(t, "index")
	if run := readJSON[store.IndexRun](t, out); code != 0 || run.Deleted != 0 || run.New != 0 || run.Skipped != 3 {
		t.Fatalf("index after the move: code %d, %s\n%s", code, out, notes)
	}
	out, _, _ = runRecall(t, "list")
	if rows := readJSON[[]store.SessionMeta](t, out); len(rows) != 2 {
		t.Fatalf("list after the move: %s", out)
	}
	if !adapter.EligibleJSONLPath(claudePath, adapter.SourceClaude) {
		t.Fatal("a transcript under a symlinked root should not be pruned")
	}
}

func TestHealthyAgyDatabaseIsReadBesideACorruptOne(t *testing.T) {
	for _, broken := range []string{"antigravity", "antigravity-cli"} {
		t.Run(broken, func(t *testing.T) {
			home := t.TempDir()
			t.Setenv("HOME", home)
			t.Setenv("TMPDIR", t.TempDir())
			t.Setenv("OLLAMA_HOST", closedOllama(t))
			healthy := map[string]string{"antigravity": "antigravity-cli", "antigravity-cli": "antigravity"}[broken]
			db := agyFixture(t, home, healthy)
			addAgySummary(t, db, "fresh", "Fresh", `["file:///tmp/fixture"]`)
			agyExec(t, db, `INSERT INTO conversations_fts VALUES ('fresh', 0, 0, 0, 'A pangolin question.', 'An answer.')`)
			bad := filepath.Join(home, ".gemini", broken, "conversation_summaries.db")
			if err := errors.Join(os.MkdirAll(filepath.Dir(bad), 0o700), os.WriteFile(bad, []byte("not a database"), 0o600)); err != nil {
				t.Fatal(err)
			}
			// What the broken database held before must survive.
			if err := fixtureStore(t).ReplaceFile(store.FileUpdate{Path: bad + "#kept", Source: adapter.SourceAgy,
				Chunks: []store.Chunk{{Source: adapter.SourceAgy, SessionID: "kept", Text: "Indexed earlier."}}}, false); err != nil {
				t.Fatal(err)
			}

			out, notes, code := runRecall(t, "list")
			if rows := readJSON[[]store.SessionMeta](t, out); code != 0 || len(rows) != 1 || rows[0].SessionID != "fresh" || !strings.Contains(notes, bad) {
				t.Errorf("list: code %d, %s\n%s", code, out, notes)
			}
			if out, notes, code = runRecall(t, "resume", "fresh"); code != 0 || !strings.Contains(out, "agy --conversation fresh") {
				t.Errorf("resume: code %d, %s\n%s", code, out, notes)
			}
			out, notes, code = runRecall(t, "index")
			if run := readJSON[store.IndexRun](t, out); code != 1 || run.New != 1 || run.Deleted != 0 || !strings.Contains(run.Error, "incomplete discovery: agy") {
				t.Errorf("index: code %d, %s\n%s", code, out, notes)
			}
			out, notes, _ = runRecall(t, "pangolin", "--mode", "lexical")
			if hits := readJSON[[]search.Result](t, out); len(hits) != 1 || hits[0].SessionID != "fresh" {
				t.Errorf("search: %s\n%s", out, notes)
			}
			if left, _ := filepath.Glob(filepath.Join(os.TempDir(), "recall-agy-*")); len(left) != 0 {
				t.Errorf("snapshots left behind: %v", left)
			}
		})
	}
}

func TestAgyPromptOnlyMirrorDoesNotReplaceTheReplies(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	cli, desktop := agyFixture(t, home, "antigravity-cli"), agyFixture(t, home, "antigravity")
	addAgySummary(t, cli, "both", "Shared", `[]`)
	agyExec(t, cli, `INSERT INTO conversations_fts VALUES ('both', 0, 0, 0, 'A pangolin question.', 'Pangolins eat ants.')`)
	addAgySummary(t, desktop, "both", "Shared", `[]`)
	agyExec(t, desktop, `UPDATE conversation_summaries SET last_modified_time='2026-11-25 00:00:00+00:00'`)
	if err := os.WriteFile(filepath.Join(home, ".gemini", "antigravity", "history.jsonl"),
		[]byte(`{"display":"A pangolin question.","timestamp":1795481347000,"conversationId":"both"}`+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if out, notes, code := runRecall(t, "index"); code != 0 {
		t.Fatalf("index: code %d, %s\n%s", code, out, notes)
	}
	out, notes, _ := runRecall(t, "ants", "--mode", "lexical")
	if hits := readJSON[[]search.Result](t, out); len(hits) != 1 || hits[0].SessionID != "both" {
		t.Fatalf("the reply is no longer searchable: %s\n%s", out, notes)
	}
}

func TestAgyCopiesAreMerged(t *testing.T) {
	// The desktop's copy is newer and has a later prompt, but not the reply.
	for _, promptIn := range []string{"fts", "history"} {
		t.Run(promptIn, func(t *testing.T) {
			home := t.TempDir()
			t.Setenv("HOME", home)
			t.Setenv("OLLAMA_HOST", closedOllama(t))
			cli, desktop := agyFixture(t, home, "antigravity-cli"), agyFixture(t, home, "antigravity")
			addAgySummary(t, cli, "both", "Shared", `["file:///tmp/fixture"]`)
			agyExec(t, cli, `INSERT INTO conversations_fts VALUES ('both', 0, 0, 0, 'A pangolin question.', 'Pangolins eat ants.')`)
			index := func(wantCode int) store.IndexRun {
				t.Helper()
				out, notes, code := runRecall(t, "index")
				if code != wantCode {
					t.Fatalf("index: code %d, want %d, %s\n%s", code, wantCode, out, notes)
				}
				return readJSON[store.IndexRun](t, out)
			}
			index(0)

			addAgySummary(t, desktop, "both", "", `[]`)
			agyExec(t, desktop, `UPDATE conversation_summaries SET last_modified_time='2026-11-26 00:00:00+00:00'`)
			prompts := []string{"A pangolin question.", "And aardvarks?"}
			var history strings.Builder
			for i, prompt := range prompts {
				if promptIn == "fts" {
					agyExec(t, desktop, `INSERT INTO conversations_fts VALUES ('both', ?, 0, 0, ?, '')`, i, prompt)
				} else {
					fmt.Fprintf(&history, `{"display":%q,"timestamp":%d,"conversationId":"both"}`+"\n", prompt, 1795481347000+i*1000)
				}
			}
			if err := os.WriteFile(filepath.Join(home, ".gemini", "antigravity", "history.jsonl"), []byte(history.String()), 0o600); err != nil {
				t.Fatal(err)
			}
			check := func() {
				t.Helper()
				for _, word := range []string{"ants", "aardvarks"} {
					out, notes, _ := runRecall(t, word, "--mode", "lexical", "--since", "2026-11-25")
					if hits := readJSON[[]search.Result](t, out); len(hits) != 1 || hits[0].SessionID != "both" || hits[0].Title != "Shared" || hits[0].Project != "/tmp/fixture" {
						t.Errorf("search %q: %s\n%s", word, out, notes)
					}
				}
				out, notes, _ := runRecall(t, "list", "--since", "2026-11-25")
				if rows := readJSON[[]store.SessionMeta](t, out); len(rows) != 1 || rows[0].SessionID != "both" {
					t.Errorf("list: %s\n%s", out, notes)
				}
			}
			if run := index(0); run.Changed != 1 || run.New != 0 || run.Deleted != 0 {
				t.Errorf("index after the desktop copied the session = %+v", run)
			}
			check()
			if run := index(0); run.Skipped != 1 {
				t.Errorf("index without a change = %+v", run)
			}

			// Summaries read the same text, whichever copy a locator names.
			st := fixtureStore(t)
			var first string
			for _, name := range []string{"antigravity-cli", "antigravity"} {
				input, _, _, err := summaryInput(st, adapter.SourceAgy, "both", filepath.Join(home, ".gemini", name, "conversation_summaries.db#both"), "", false)
				if first == "" {
					first = input
				}
				if err != nil || input != first || strings.Count(input, "pangolin question") != 1 || !strings.Contains(input, "ants") || !strings.Contains(input, "aardvarks") {
					t.Errorf("summary input from %s: %q (%v)", name, input, err)
				}
			}

			// While one copy can't be read, what it added stays.
			desktop.Close()
			path := filepath.Join(home, ".gemini", "antigravity", "conversation_summaries.db")
			_ = os.Remove(path + "-wal")
			if err := os.WriteFile(path, []byte("not a database"), 0o600); err != nil {
				t.Fatal(err)
			}
			index(1)
			check()
		})
	}
}

func TestAgyCopyInAnotherDatabaseKeepsVectorsAndMode(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("RECALL_EMBED_MODEL", "")
	t.Setenv("OLLAMA_HOST", testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) }).URL)
	desktop := agyFixture(t, home, "antigravity")
	agyExec(t, desktop, `ALTER TABLE conversation_summaries ADD COLUMN nesting_depth INTEGER DEFAULT 0`)
	agyExec(t, desktop, `INSERT INTO conversation_summaries VALUES ('chat', 'Chat', '[]', 1, '2026-11-24', '2026-11-24', 0),
		('sub', 'Sub', '[]', 1, '2026-11-24', '2026-11-24', 1)`)
	const text = `INSERT INTO conversations_fts VALUES ('chat', 0, 0, 0, 'A pangolin question.', ''), ('sub', 0, 0, 0, 'A pangolin errand.', '')`
	agyExec(t, desktop, text)
	index := func(wantChunks int) {
		t.Helper()
		out, notes, code := runRecall(t, "index")
		if run := readJSON[store.IndexRun](t, out); code != 0 || run.Chunks != wantChunks || run.PendingChunks != 0 {
			t.Fatalf("index: code %d, want %d chunks, %s\n%s", code, wantChunks, out, notes)
		}
	}
	index(1)

	// The CLI database takes over the locators. Its older schema can't tell that
	// one of the sessions is a subagent's.
	cli := agyFixture(t, home, "antigravity-cli")
	addAgySummary(t, cli, "chat", "Chat", `[]`)
	addAgySummary(t, cli, "sub", "Sub", `[]`)
	agyExec(t, cli, text)
	index(0)
	for _, mode := range []string{"semantic", "lexical"} {
		out, notes, _ := runRecall(t, "pangolin", "--mode", mode)
		if hits := readJSON[[]search.Result](t, out); len(hits) != 1 || hits[0].SessionID != "chat" || !strings.Contains(hits[0].Path, "antigravity-cli") {
			t.Errorf("%s search: %s\n%s", mode, out, notes)
		}
	}
}
