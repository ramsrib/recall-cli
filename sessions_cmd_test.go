package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ramsrib/recall-cli/internal/store"
)

func TestPinRejectsWhatItCannotPin(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	for _, id := range []string{"one", "two"} {
		claudeTranscript(t, id, claudeUser(id, "Session "+id))
	}
	for _, tc := range []struct {
		args []string
		code int
	}{
		{[]string{"pin", "one", "two"}, 2},
		{[]string{"unpin", "one", "two"}, 2},
		{[]string{"resume", "one", "two"}, 2},
		{[]string{"pin", "missing", "--source", "claude"}, 1},
		{[]string{"pin", "one", "--source", "codex"}, 1},
		{[]string{"pin", "one", "--source", "claude"}, 0},
	} {
		if out, notes, code := runRecall(t, tc.args...); code != tc.code || (out == "") != (code != 0) {
			t.Errorf("%v: code %d, want %d: %s\n%s", tc.args, code, tc.code, out, notes)
		}
	}
	out, _, _ := runRecall(t, "list")
	for _, s := range readJSON[[]store.SessionMeta](t, out) {
		if s.Pinned != (s.SessionID == "one") {
			t.Errorf("%s pinned = %t", s.SessionID, s.Pinned)
		}
	}
}

func TestResumeUnarchivesArchivedCodexSession(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := filepath.Join(home, ".codex", "archived_sessions")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	line := `{"type":"session_meta","payload":{"id":"shelved","cwd":"/tmp/fixture"}}` + "\n"
	if err := os.WriteFile(filepath.Join(dir, "rollout-shelved.jsonl"), []byte(line), 0o600); err != nil {
		t.Fatal(err)
	}
	out, notes, code := runRecall(t, "resume", "shelved")
	const want = "codex unarchive shelved && codex --dangerously-bypass-approvals-and-sandbox resume shelved"
	if row := readJSON[map[string]string](t, out); code != 0 || row["command"] != want {
		t.Fatalf("resume: code %d, %s\n%s", code, out, notes)
	}
}
