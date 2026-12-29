package main

import (
	"database/sql"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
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

func TestAgyPromptsMissingFromTextAreMerged(t *testing.T) {
	const exchange, prompt = "USER:\nA pangolin question.\n\nASSISTANT:\nPangolins eat ants.\n\n", "USER:\nAnd aardvarks?\n\n"
	const before, after = 1795395600000, 1795651200000 // the exchange was on 2026-11-24
	for name, tc := range map[string]struct {
		inText bool // the desktop's FTS has the question
		sentAt int64
		want   string
	}{
		"newer than the text":           {true, after, exchange + prompt},
		"newer with nothing in common":  {false, after, exchange + prompt},
		"older, with nothing in common": {false, before, prompt + exchange},
	} {
		t.Run(name, func(t *testing.T) {
			home := t.TempDir()
			t.Setenv("HOME", home)
			t.Setenv("OLLAMA_HOST", closedOllama(t))
			cli, desktop := agyFixture(t, home, "antigravity-cli"), agyFixture(t, home, "antigravity")
			addAgySummary(t, cli, "both", "Shared", `[]`)
			agyExec(t, cli, `INSERT INTO conversations_fts VALUES ('both', 0, 0, 0, 'A pangolin question.', 'Pangolins eat ants.')`)
			addAgySummary(t, desktop, "both", "Shared", `[]`)
			agyExec(t, desktop, `UPDATE conversation_summaries SET last_modified_time='2026-11-26 00:00:00+00:00', last_user_input_time='2026-11-26 00:00:00+00:00'`)
			if tc.inText {
				agyExec(t, desktop, `INSERT INTO conversations_fts VALUES ('both', 0, 0, 0, 'A pangolin question.', '')`)
			}
			if err := os.WriteFile(filepath.Join(home, ".gemini", "antigravity", "history.jsonl"),
				fmt.Appendf(nil, `{"display":"And aardvarks?","timestamp":%d,"conversationId":"both"}`+"\n", tc.sentAt), 0o600); err != nil {
				t.Fatal(err)
			}
			if out, notes, code := runRecall(t, "index"); code != 0 {
				t.Fatalf("index: code %d, %s\n%s", code, out, notes)
			}
			out, notes, _ := runRecall(t, "aardvarks", "--mode", "lexical")
			if hits := readJSON[[]search.Result](t, out); len(hits) != 1 {
				t.Errorf("the prompt is not searchable: %s\n%s", out, notes)
			}
			input, _, _, err := summaryInput(fixtureStore(t), adapter.SourceAgy, "both", filepath.Join(home, ".gemini", "antigravity-cli", "conversation_summaries.db#both"), "", false)
			if err != nil || input != tc.want {
				t.Errorf("transcript = %q (%v), want %q", input, err, tc.want)
			}
		})
	}
}

func TestAgyTurnsKeepTheirOwnTimes(t *testing.T) {
	const minute = int64(60_000)
	const start = int64(1795481340000) // Unix milliseconds
	type prompt struct {
		text string
		at   int64
	}
	for name, tc := range map[string]struct {
		rows, history []prompt // in the CLI's FTS, and in the desktop's history.jsonl
		want          []prompt
	}{
		"a prompt between two rows": {
			[]prompt{{"Earliest.", start}, {"Latest.", start + 9*minute}}, []prompt{{"Middle.", start + 5*minute}},
			[]prompt{{"Earliest.", start}, {"Middle.", start + 5*minute}, {"Latest.", start + 9*minute}},
		},
		"rows without times, written together": { // only the last prompt's time is known
			[]prompt{{"Earliest.", 0}, {"Latest.", 0}}, []prompt{{"Middle.", start + 3000}},
			[]prompt{{"Earliest.", start + 9*minute}, {"Middle.", start + 3000}, {"Latest.", start + 9*minute}},
		},
		"the same prompt again": {
			[]prompt{{"Continue.", start}}, []prompt{{"Continue.", start}, {"Continue.", start + minute/2}},
			[]prompt{{"Continue.", start}, {"Continue.", start + minute/2}},
		},
	} {
		t.Run(name, func(t *testing.T) {
			home := t.TempDir()
			t.Setenv("HOME", home)
			cli, desktop := agyFixture(t, home, "antigravity-cli"), agyFixture(t, home, "antigravity")
			addAgySummary(t, cli, "both", "Shared", `[]`)
			addAgySummary(t, desktop, "both", "Shared", `[]`)
			for i, p := range tc.rows {
				agyExec(t, cli, `INSERT INTO conversations_fts VALUES ('both', ?, ?, ?, ?, '')`, i, (start+9*minute)*1e6, p.at*1e6, p.text)
			}
			var history strings.Builder
			for _, p := range tc.history {
				fmt.Fprintf(&history, `{"display":%q,"timestamp":%d,"conversationId":"both"}`+"\n", p.text, p.at)
			}
			if err := os.WriteFile(filepath.Join(home, ".gemini", "antigravity", "history.jsonl"), []byte(history.String()), 0o600); err != nil {
				t.Fatal(err)
			}
			disc, err := adapter.Discover()
			if err != nil {
				t.Fatal(err)
			}
			defer disc.Close()
			records, err := adapter.Parse(disc.Files[0])
			if err != nil || len(disc.Files) != 1 {
				t.Fatalf("%d sessions, %v", len(disc.Files), err)
			}
			var got []prompt
			for _, r := range records {
				got = append(got, prompt{r.Text, r.Timestamp * 1000})
			}
			if !slices.Equal(got, tc.want) {
				t.Errorf("got %v, want %v", got, tc.want)
			}
		})
	}
}

// A turn's row has one time, that of its last reply, which can come much later.
func TestAgyPromptKeepsItsSendTime(t *testing.T) {
	const sent, replied = int64(1795481340), int64(1795482540)
	for _, historyIn := range []string{"antigravity-cli", "antigravity"} {
		t.Run("history in "+historyIn, func(t *testing.T) {
			home := t.TempDir()
			t.Setenv("HOME", home)
			for _, name := range []string{"antigravity-cli", "antigravity"} {
				addAgySummary(t, agyFixture(t, home, name), "turn", "Shared", `[]`)
			}
			cli, err := sql.Open("sqlite", filepath.Join(home, ".gemini", "antigravity-cli", "conversation_summaries.db"))
			if err != nil {
				t.Fatal(err)
			}
			defer cli.Close()
			agyExec(t, cli, `INSERT INTO conversations_fts VALUES ('turn', 0, ?, ?, 'A question.', 'An answer.')`, replied*1e9, replied*1e9)
			line := fmt.Sprintf(`{"display":"A question.","timestamp":%d,"conversationId":"turn"}`+"\n", sent*1000)
			if err := os.WriteFile(filepath.Join(home, ".gemini", historyIn, "history.jsonl"), []byte(line), 0o600); err != nil {
				t.Fatal(err)
			}
			disc, err := adapter.Discover()
			if err != nil || len(disc.Files) != 1 {
				t.Fatalf("%d sessions, %v", len(disc.Files), err)
			}
			defer disc.Close()
			records, err := adapter.Parse(disc.Files[0])
			if err != nil || len(records) != 2 || records[0].Timestamp != sent || records[1].Timestamp != replied {
				t.Errorf("got %+v, %v; want the prompt at %d and the reply at %d", records, err, sent, replied)
			}
		})
	}
}

// A summary is cached by the session's revision, so new parsing rules must change it.
func TestAgyParseVersionChangesTheRevision(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	addAgySummary(t, agyFixture(t, home, "antigravity-cli"), "one", "One", `[]`)
	revision := func() int64 {
		disc, err := adapter.Discover()
		if err != nil || len(disc.Files) != 1 {
			t.Fatalf("%d sessions, %v", len(disc.Files), err)
		}
		defer disc.Close()
		mtime, _, _, err := disc.Files[0].Stamp()
		if err != nil {
			t.Fatal(err)
		}
		return mtime
	}
	before, again := revision(), revision()
	adapter.AgyParseVersion++
	defer func() { adapter.AgyParseVersion-- }()
	if after := revision(); before != again || after == before {
		t.Errorf("revisions %d, %d, then %d with new rules", before, again, after)
	}
}

func TestUnreadableAgyDatabaseKeepsCompleteSessions(t *testing.T) {
	const question, reply = "A pangolin question.", "Pangolins eat ants."
	for _, broken := range []string{"antigravity-cli", "antigravity"} {
		for _, indexed := range []bool{true, false} { // or only read by summary since the copy appeared
			t.Run(fmt.Sprintf("%s/indexed=%v", broken, indexed), func(t *testing.T) {
				home := t.TempDir()
				t.Setenv("HOME", home)
				t.Setenv("OLLAMA_HOST", closedOllama(t))
				bin := t.TempDir()
				t.Setenv("PATH", bin+":/usr/bin:/bin")
				// The fake summary says how much of the session it was given.
				script := "#!/bin/sh\nwhile [ $# -gt 0 ]; do [ \"$1\" = -o ] && out=$2; shift; done\n" +
					"n=$(grep -c -e pangolin -e ants)\necho \"Gist: read $n texts\" > \"$out\"\n"
				if err := os.WriteFile(filepath.Join(bin, "codex"), []byte(script), 0o700); err != nil {
					t.Fatal(err)
				}
				run := func(wantCode int, args ...string) string {
					t.Helper()
					out, notes, code := runRecall(t, args...)
					if code != wantCode {
						t.Errorf("%v: code %d, want %d, %s\n%s", args, code, wantCode, out, notes)
					}
					return out
				}
				// The healthy database has only the question; the broken one also the reply.
				healthy := map[string]string{"antigravity": "antigravity-cli", "antigravity-cli": "antigravity"}[broken]
				first, second := agyFixture(t, home, "antigravity-cli"), agyFixture(t, home, "antigravity")
				partial, full := first, second
				if healthy == "antigravity" {
					partial, full = second, first
				}
				addAgySummary(t, first, "both", "Shared", `[]`)
				if !indexed {
					run(0, "index")
				}
				addAgySummary(t, second, "both", "Shared", `[]`)
				agyExec(t, partial, `INSERT INTO conversations_fts VALUES ('both', 0, 0, 0, ?, '')`, question)
				agyExec(t, full, `INSERT INTO conversations_fts VALUES ('both', 0, 0, 0, ?, ?)`, question, reply)
				if indexed {
					run(0, "index")
				}
				if out := run(0, "summary", "both"); !strings.Contains(out, "read 2 texts") {
					t.Fatalf("complete summary: %s", out)
				}

				full.Close()
				path := filepath.Join(home, ".gemini", broken, "conversation_summaries.db")
				_ = os.Remove(path + "-wal")
				if err := os.WriteFile(path, []byte("not a database"), 0o600); err != nil {
					t.Fatal(err)
				}
				agyExec(t, partial, `UPDATE conversation_summaries SET last_modified_time='2026-11-26 00:00:00+00:00'`)
				run(1, "index")
				var rows int
				if err := rawIndexDB(t).QueryRow(`SELECT (SELECT COUNT(*) FROM files)*10+(SELECT COUNT(*) FROM sessions)`).Scan(&rows); err != nil || rows != 11 {
					t.Errorf("files and sessions = %d (%v), want 1 of each", rows, err)
				}
				if indexed {
					if hits := readJSON[[]search.Result](t, run(0, "ants", "--mode", "lexical")); len(hits) != 1 {
						t.Errorf("the reply is gone: %+v", hits)
					}
				}
				if listed := readJSON[[]store.SessionMeta](t, run(0, "list")); len(listed) != 1 || !strings.Contains(listed[0].Path, "antigravity-cli") {
					t.Errorf("list = %+v", listed)
				}
				run(1, "summary", "both")
				run(1, "summary", "both", "--refresh")
				if out := run(0, "summary", "both", "--cached-only"); !strings.Contains(out, "read 2 texts") {
					t.Errorf("the complete summary was replaced: %s", out)
				}
			})
		}
	}
}
