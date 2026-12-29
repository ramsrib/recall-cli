package main

import (
	"errors"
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
