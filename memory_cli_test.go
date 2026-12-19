package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ramsrib/recall-cli/internal/adapter"
	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/search"
	"github.com/ramsrib/recall-cli/internal/store"
)

func TestMemoryIndexSearchAndList(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")

	transcript := claudeTranscript(t, "chat", claudeUser("chat", "Cinnabar came up during the chat."))
	claude := filepath.Join(home, ".claude", "projects", "-Users-test-recall-cli", "memory", "MEMORY.md")
	codex := filepath.Join(home, ".codex", "memories", "nested", "fact.md")
	for path, content := range map[string]string{
		claude: "---\nname: Curated release note\ndescription: The cinnabar setting is active.\n---\nRemember the release setting.\n",
		codex:  "# Codex release note\nCinnabar is the current release color.\n",
	} {
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	run := func(args ...string) string {
		t.Helper()
		out, notes, code := recallCLI(t, args...)
		if code != 0 {
			t.Fatalf("recall %v: code %d\n%s\n%s", args, code, out, notes)
		}
		return out
	}
	checkSearch := func(expected map[string]string, args ...string) {
		t.Helper()
		hits := readJSON[[]search.Result](t, run(args...))
		seen := make(map[string]bool, len(hits))
		if len(hits) != len(expected) {
			t.Fatalf("recall %v: hits %+v, want paths %v", args, hits, expected)
		}
		for _, hit := range hits {
			if seen[hit.Path] || expected[hit.Path] != hit.Source {
				t.Fatalf("recall %v: unexpected hit %+v", args, hit)
			}
			if hit.Source == adapter.Memory && (hit.Role != "memory" || hit.Title == "" || hit.SessionID == "") {
				t.Fatalf("recall %v: incomplete memory metadata %+v", args, hit)
			}
			seen[hit.Path] = true
		}
	}

	if result := readJSON[store.IndexRun](t, run("index")); result.New != 3 {
		t.Fatalf("initial index = %+v, want three new files", result)
	}
	checkSearch(map[string]string{claude: adapter.Memory, codex: adapter.Memory, transcript: "claude"}, "cinnabar")
	checkSearch(map[string]string{claude: adapter.Memory, codex: adapter.Memory}, "memory", "cinnabar")
	checkSearch(map[string]string{claude: adapter.Memory, codex: adapter.Memory}, "memory", "--source", "claude", "--", "cinnabar")
	checkSearch(map[string]string{claude: adapter.Memory}, "cinnabar", "--source", "memory", "--project", "recall-cli")
	if _, _, code := runRecall(t, "list", "--source", "memory"); code != 2 {
		t.Fatalf("list --source memory: code %d, want 2", code)
	}
	if rows := readJSON[[]store.SessionMeta](t, run("list")); len(rows) != 1 || rows[0].SessionID != "chat" {
		t.Fatalf("list = %+v, want just the chat session", rows)
	}

	if result := readJSON[store.IndexRun](t, run("index")); result.Skipped != 3 || result.Changed != 0 {
		t.Fatalf("unchanged index = %+v, want all three files skipped", result)
	}
	// Notes are never resumed, but an index without a parse version redoes them once.
	if _, err := rawIndexDB(t).Exec(`UPDATE files SET cursor=json_remove(cursor, '$.parse_version')`); err != nil {
		t.Fatal(err)
	}
	if result := readJSON[store.IndexRun](t, run("index")); result.Changed != 3 || result.Skipped != 0 {
		t.Fatalf("unversioned index = %+v, want all three files replaced", result)
	}
	if result := readJSON[store.IndexRun](t, run("index")); result.Skipped != 3 || result.Changed != 0 {
		t.Fatalf("index after the upgrade = %+v, want all three files skipped", result)
	}

	if err := os.WriteFile(claude, []byte("# Revised note\nUltramarine is now active.\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(codex, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if result := readJSON[store.IndexRun](t, run("index")); result.Changed != 2 || result.Appended != 0 {
		t.Fatalf("edited memory index = %+v, want both files replaced", result)
	}
	checkSearch(nil, "memory", "cinnabar", "--mode", "lexical")
	checkSearch(map[string]string{claude: adapter.Memory}, "memory", "ultramarine", "--mode", "lexical")
}
