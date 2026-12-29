package main

import (
	"encoding/json"
	"flag"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/search"
	"github.com/ramsrib/recall-cli/internal/store"
)

var snakeCaseKey = regexp.MustCompile(`^[a-z][a-z0-9_]*$`)

func assertExactKeys(t *testing.T, label string, obj map[string]any, want ...string) {
	t.Helper()
	got := make([]string, 0, len(obj))
	for k := range obj {
		if !snakeCaseKey.MatchString(k) {
			t.Errorf("%s: non-snake_case JSON key %q", label, k)
		}
		got = append(got, k)
	}
	slices.Sort(got)
	slices.Sort(want)
	if !slices.Equal(got, want) {
		t.Errorf("%s: JSON keys = %v, want %v", label, got, want)
	}
}

func TestJSONContractsEmptyAndPopulated(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("OLLAMA_HOST", closedOllama(t))

	// Empty list commands MUST serialize as [] (never null).
	for _, tc := range []struct {
		name string
		args []string
	}{
		{"list empty", []string{"list"}},
		{"log empty", []string{"log"}},
		{"index history empty", []string{"index", "--history"}},
		{"search lexical empty", []string{"nonexistent", "--mode", "lexical"}},
		{"search all empty", []string{"nonexistent", "--all"}},
		{"memory empty", []string{"memory", "nonexistent", "--mode", "lexical"}},
	} {
		out, notes, code := runRecall(t, tc.args...)
		if code != 0 || out != "[]\n" {
			t.Fatalf("%s: code=%d stdout=%q stderr=%q, want []\\n", tc.name, code, out, notes)
		}
	}

	// Config dir and index DB permissions should be private by default.
	dirInfo, err := os.Stat(filepath.Join(home, ".config", "recall"))
	if err != nil || dirInfo.Mode().Perm() != 0o700 {
		t.Fatalf("config dir perm = %o (%v), want 0700", dirInfo.Mode().Perm(), err)
	}
	dbInfo, err := os.Stat(filepath.Join(home, ".config", "recall", "index.db"))
	if err != nil || dbInfo.Mode().Perm() != 0o600 {
		t.Fatalf("index.db perm = %o (%v), want 0600", dbInfo.Mode().Perm(), err)
	}

	// Populate one Claude session and run every JSON-producing command.
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	claudeTranscript(t, "s-contract", claudeUser("s-contract", "Contract verification saffron."))

	// 1. index
	out, notes, code := runRecall(t, "index")
	if code != 0 {
		t.Fatalf("index: code=%d stderr=%s", code, notes)
	}
	indexObj := readJSON[map[string]any](t, out)
	assertExactKeys(t, "index", indexObj,
		"started_at", "duration_ms", "embed_ms", "status", "model", "host", "interactive",
		"new", "appended", "changed", "remodeled", "skipped", "deleted",
		"chunks", "pending_chunks", "embed_error", "text_completed_at", "files",
	)
	files := indexObj["files"].([]any)
	assertExactKeys(t, "index.files[0]", files[0].(map[string]any), "path", "how", "chunks", "ms", "embed_ms")

	// 2. index --history
	out, notes, code = runRecall(t, "index", "--history")
	if code != 0 {
		t.Fatalf("index --history: code=%d stderr=%s", code, notes)
	}
	hist := readJSON[[]map[string]any](t, out)
	if len(hist) != 1 {
		t.Fatalf("history len = %d, want 1", len(hist))
	}
	assertExactKeys(t, "index --history[0]", hist[0],
		"started_at", "duration_ms", "embed_ms", "status", "model", "host", "interactive",
		"new", "appended", "changed", "remodeled", "skipped", "deleted",
		"chunks", "pending_chunks", "embed_error", "text_completed_at", "files",
	)

	// 3. search
	out, notes, code = runRecall(t, "saffron")
	if code != 0 {
		t.Fatalf("search: code=%d stderr=%s", code, notes)
	}
	hits := readJSON[[]map[string]any](t, out)
	if len(hits) != 1 {
		t.Fatalf("search hits = %d, want 1", len(hits))
	}
	assertExactKeys(t, "search[0]", hits[0],
		"source", "session_id", "project", "title", "role", "ts", "path", "score", "snippet",
	)

	// 4. log
	out, notes, code = runRecall(t, "log")
	if code != 0 {
		t.Fatalf("log: code=%d stderr=%s", code, notes)
	}
	logs := readJSON[[]map[string]any](t, out)
	if len(logs) == 0 {
		t.Fatalf("log empty after search")
	}
	assertExactKeys(t, "log[0]", logs[0],
		"ts", "query", "mode", "limit", "model", "n_results", "top_sessions", "duration_ms",
	)

	// 5. pin + unpin
	out, notes, code = runRecall(t, "pin", "s-contract")
	if code != 0 {
		t.Fatalf("pin: code=%d stderr=%s", code, notes)
	}
	assertExactKeys(t, "pin", readJSON[map[string]any](t, out), "pinned", "session_id", "source")

	// 6. list (with pinned_at present)
	out, notes, code = runRecall(t, "list")
	if code != 0 {
		t.Fatalf("list: code=%d stderr=%s", code, notes)
	}
	sessions := readJSON[[]map[string]any](t, out)
	if len(sessions) != 1 {
		t.Fatalf("list len = %d, want 1", len(sessions))
	}
	assertExactKeys(t, "list[0]", sessions[0],
		"source", "session_id", "project", "title", "first_ts", "last_ts",
		"msg_count", "path", "pinned", "pinned_at", "has_summary", "archived", "mode",
	)

	// 7. resume
	out, notes, code = runRecall(t, "resume", "s-contract")
	if code != 0 {
		t.Fatalf("resume: code=%d stderr=%s", code, notes)
	}
	assertExactKeys(t, "resume", readJSON[map[string]any](t, out),
		"command", "cwd", "path", "session_id", "source",
	)

	// 8. summary --cached-only (miss -> empty summary string, gist -> summary omitted, error -> session_id+error)
	out, notes, code = runRecall(t, "summary", "s-contract", "--cached-only")
	if code != 0 {
		t.Fatalf("summary --cached-only: code=%d stderr=%s", code, notes)
	}
	assertExactKeys(t, "summary", readJSON[map[string]any](t, out),
		"cached", "gist", "session_id", "source", "summary",
	)
	out, notes, code = runRecall(t, "summary", "s-contract", "--cached-only", "--gist")
	if code != 0 {
		t.Fatalf("summary --gist: code=%d stderr=%s", code, notes)
	}
	assertExactKeys(t, "summary --gist", readJSON[map[string]any](t, out),
		"cached", "gist", "session_id", "source",
	)
	out, _, code = runRecall(t, "summary", "does-not-exist", "--cached-only")
	if code != 1 {
		t.Fatalf("summary missing: code=%d, want 1", code)
	}
	assertExactKeys(t, "summary error", readJSON[map[string]any](t, out), "session_id", "error")

	// 9. unpin works even after the transcript is deleted and pruned from sessions
	if err := os.Remove(filepath.Join(home, ".claude", "projects", "fixture", "s-contract.jsonl")); err != nil {
		t.Fatal(err)
	}
	if _, _, code := runRecall(t, "list"); code != 0 {
		t.Fatalf("list prune failed: code=%d", code)
	}
	out, notes, code = runRecall(t, "unpin", "s-contract")
	if code != 0 {
		t.Fatalf("unpin after prune: code=%d stderr=%s", code, notes)
	}
	unpinned := readJSON[map[string]any](t, out)
	assertExactKeys(t, "unpin", unpinned, "pinned", "session_id", "source")
	if unpinned["pinned"] != false || unpinned["source"] != "claude" {
		t.Fatalf("unpin result = %+v", unpinned)
	}
}

func TestCLIValidationAndUsageErrors(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	for _, tc := range []struct {
		name     string
		args     []string
		wantCode int
		wantErr  string
	}{
		{"no args", nil, 2, "Usage:"},
		{"bad search mode", []string{"foo", "--mode", "semnatic"}, 2, "unknown --mode"},
		{"bad mode with --all", []string{"foo", "--all", "--mode", "bogus"}, 2, "unknown --mode"},
		{"bad search source", []string{"foo", "--source", "antigravity"}, 2, "unknown --source"},
		{"bad search since", []string{"foo", "--since", "yesterday"}, 2, "bad --since"},
		{"bad list mode", []string{"list", "--mode", "bogus"}, 2, "unknown --mode"},
		{"bad list source", []string{"list", "--source", "bogus"}, 2, "unknown --source"},
		{"extra list args", []string{"list", "extra"}, 2, "unexpected arguments"},
		{"extra log args", []string{"log", "extra"}, 2, "unexpected arguments"},
		{"extra index args", []string{"index", "extra"}, 2, "unexpected arguments"},
		{"pin missing id", []string{"pin"}, 2, "usage: recall pin"},
		{"pin bad source", []string{"pin", "id", "--source", "bogus"}, 2, "unknown --source"},
		{"resume missing id", []string{"resume"}, 2, "usage: recall resume"},
		{"summary missing id", []string{"summary"}, 2, "Usage: recall summary"},
	} {
		out, notes, code := runRecall(t, tc.args...)
		if code != tc.wantCode || out != "" || !strings.Contains(notes, tc.wantErr) {
			t.Errorf("%s: code=%d stdout=%q stderr=%q, want code=%d err~=%q",
				tc.name, code, out, notes, tc.wantCode, tc.wantErr)
		}
	}

	out, notes, code := runRecall(t, "--version")
	if code != 0 || !strings.HasPrefix(out, "recall ") || notes != "" {
		t.Errorf("--version: code=%d stdout=%q stderr=%q", code, out, notes)
	}
}

func TestSplitArgsAndDoubleDash(t *testing.T) {
	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	fs.Bool("pretty", false, "")
	fs.String("mode", "hybrid", "")

	flags, pos := splitArgs(fs, []string{"hello", "--mode", "lexical", "--pretty", "world"})
	if !slices.Equal(flags, []string{"--mode", "lexical", "--pretty"}) || !slices.Equal(pos, []string{"hello", "world"}) {
		t.Fatalf("split flags=%v pos=%v", flags, pos)
	}

	// "--" terminates flag parsing so queries containing dashes work.
	flags, pos = splitArgs(fs, []string{"--mode", "lexical", "--", "-v", "--pretty"})
	if !slices.Equal(flags, []string{"--mode", "lexical"}) || !slices.Equal(pos, []string{"-v", "--pretty"}) {
		t.Fatalf("double-dash flags=%v pos=%v", flags, pos)
	}

	// End-to-end: searching for a dashed flag token via "--".
	t.Setenv("HOME", t.TempDir())
	path := claudeTranscript(t, "dash", claudeUser("dash", "Passed --dangerously-skip-permissions flag."))
	st := fixtureStore(t)
	if err := st.ReplaceFile(store.FileUpdate{
		Path: path, Source: "claude",
		Chunks: []store.Chunk{{Source: "claude", SessionID: "dash", Text: "Passed --dangerously-skip-permissions flag."}},
	}, false); err != nil {
		t.Fatal(err)
	}
	out, notes, code := runRecall(t, "--mode", "lexical", "--", "--dangerously-skip-permissions")
	hits := readJSON[[]search.Result](t, out)
	if code != 0 || len(hits) != 1 || hits[0].SessionID != "dash" {
		t.Fatalf("dashed query: code=%d stdout=%s stderr=%s", code, out, notes)
	}
}

func TestParseSinceFormats(t *testing.T) {
	loc := time.FixedZone("PST", -8*3600)
	now := time.Date(2026, 12, 17, 15, 30, 0, 0, loc)

	if ts, err := parseSince("", now); err != nil || ts != 0 {
		t.Fatalf("empty: %d (%v)", ts, err)
	}
	wantDate := time.Date(2026, 12, 10, 0, 0, 0, 0, loc).Unix()
	if ts, err := parseSince("2026-12-10", now); err != nil || ts != wantDate {
		t.Fatalf("YYYY-MM-DD = %d (%v), want %d", ts, err, wantDate)
	}
	if ts, err := parseSince("7d", now); err != nil || ts != now.Add(-7*24*time.Hour).Unix() {
		t.Fatalf("7d = %d (%v)", ts, err)
	}
	if ts, err := parseSince("2w", now); err != nil || ts != now.Add(-14*24*time.Hour).Unix() {
		t.Fatalf("2w = %d (%v)", ts, err)
	}
	if ts, err := parseSince("24h", now); err != nil || ts != now.Add(-24*time.Hour).Unix() {
		t.Fatalf("24h = %d (%v)", ts, err)
	}
	if ts, err := parseSince("2026-12-17T00:00:00Z", now); err != nil || ts != 1797465600 {
		t.Fatalf("RFC3339 = %d (%v)", ts, err)
	}
	for _, bad := range []string{"0d", "-5d", "abc", "2026-13-45"} {
		if _, err := parseSince(bad, now); err == nil {
			t.Errorf("parseSince(%q) succeeded, want error", bad)
		}
	}
}

func TestSearchHidesCallingSessionAcrossAllHarnesses(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	st := fixtureStore(t)
	add := func(src, id string) {
		path := claudeTranscript(t, src+"-"+id, claudeUser(id, "verbena"))
		if err := st.ReplaceFile(store.FileUpdate{
			Path: path, Source: src,
			Chunks: []store.Chunk{{Source: src, SessionID: id, Text: "verbena"}},
		}, false); err != nil {
			t.Fatal(err)
		}
	}
	add("claude", "c-self")
	add("codex", "x-self")
	add("claude", "keep-me")

	t.Setenv("CLAUDE_CODE_SESSION_ID", "c-self")
	t.Setenv("CODEX_THREAD_ID", "x-self")

	out, notes, code := runRecall(t, "verbena", "--mode", "lexical")
	hits := readJSON[[]search.Result](t, out)
	if code != 0 || len(hits) != 1 || hits[0].SessionID != "keep-me" {
		t.Fatalf("caller exclusion across harnesses: code=%d stdout=%s stderr=%s", code, out, notes)
	}

	out, notes, code = runRecall(t, "verbena", "--mode", "lexical", "--include-self")
	hits = readJSON[[]search.Result](t, out)
	if code != 0 || len(hits) != 3 {
		t.Fatalf("--include-self: code=%d stdout=%s stderr=%s", code, out, notes)
	}
}

func TestIndexInheritsRecordedModelWhenUnset(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", "")
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	claudeTranscript(t, "m1", claudeUser("m1", "Model inheritance test."))

	// Switch to custom model explicitly.
	out, notes, code := runRecall(t, "index", "--model", "bge-m3")
	run := readJSON[store.IndexRun](t, out)
	if code != 0 || run.Model != "bge-m3" || run.Chunks != 1 {
		t.Fatalf("explicit switch: code=%d stdout=%s stderr=%s", code, out, notes)
	}

	// Plain `recall index` with no --model and no RECALL_EMBED_MODEL must keep bge-m3.
	out, notes, code = runRecall(t, "index")
	run = readJSON[store.IndexRun](t, out)
	if code != 0 || run.Model != "bge-m3" || run.Remodeled != 0 || run.Skipped != 1 {
		t.Fatalf("plain index reverted model: code=%d stdout=%s stderr=%s", code, out, notes)
	}
}

func TestPinRefreshesRegistryOnUnindexedSession(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	claudeTranscript(t, "brand-new", claudeUser("brand-new", "Created just now."))

	out, notes, code := runRecall(t, "pin", "brand-new")
	if code != 0 {
		t.Fatalf("pin unindexed: code=%d stdout=%s stderr=%s", code, out, notes)
	}
	res := readJSON[pinResponse](t, out)
	if !res.Pinned || res.Source != "claude" || res.SessionID != "brand-new" {
		t.Fatalf("pin response = %+v", res)
	}
}

func TestProjectFilterEscapesLikeWildcards(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	st := fixtureStore(t)
	for _, tc := range []struct{ id, project string }{
		{"exact", "/work/my_app"},
		{"false-match", "/work/myXapp"},
	} {
		path := claudeTranscript(t, tc.id, claudeUser(tc.id, "dahlia"))
		if err := st.ReplaceFile(store.FileUpdate{
			Path: path, Source: "claude",
			Chunks: []store.Chunk{{Source: "claude", SessionID: tc.id, Project: tc.project, Text: "dahlia"}},
		}, false); err != nil {
			t.Fatal(err)
		}
		if err := st.UpsertSession(store.SessionRow{
			Path: path, Source: "claude", SessionID: tc.id, Project: tc.project, Mode: "interactive",
		}); err != nil {
			t.Fatal(err)
		}
	}

	out, notes, code := runRecall(t, "dahlia", "--mode", "lexical", "--project", "my_app")
	hits := readJSON[[]search.Result](t, out)
	if code != 0 || len(hits) != 1 || hits[0].SessionID != "exact" {
		t.Fatalf("search --project wildcard leak: code=%d stdout=%s stderr=%s", code, out, notes)
	}
	var raw []map[string]any
	if err := json.Unmarshal([]byte(out), &raw); err != nil || len(raw) != 1 {
		t.Fatalf("invalid json: %v", err)
	}
}

func TestUpgradeTightensLegacyPermissions(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("OLLAMA_HOST", closedOllama(t))

	cfgDir := filepath.Join(home, ".config", "recall")
	if err := os.MkdirAll(cfgDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(cfgDir, 0o755); err != nil {
		t.Fatal(err)
	}
	dbPath := filepath.Join(cfgDir, "index.db")
	lockPath := filepath.Join(cfgDir, "index.lock")
	for _, p := range []string{dbPath, lockPath} {
		if err := os.WriteFile(p, nil, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(p, 0o644); err != nil {
			t.Fatal(err)
		}
	}

	if _, notes, code := runRecall(t, "index"); code != 0 {
		t.Fatalf("index on legacy perms: code=%d stderr=%s", code, notes)
	}
	if fi, err := os.Stat(cfgDir); err != nil || fi.Mode().Perm() != 0o700 {
		t.Errorf("dir perm = %o (%v), want 0700", fi.Mode().Perm(), err)
	}
	for _, p := range []string{dbPath, lockPath} {
		if fi, err := os.Stat(p); err != nil || fi.Mode().Perm() != 0o600 {
			t.Errorf("%s perm = %o (%v), want 0600", filepath.Base(p), fi.Mode().Perm(), err)
		}
	}
}

type fullDisk struct{}

func (fullDisk) Write([]byte) (int, error) { return 0, syscall.ENOSPC }

func TestFailedOutputIsAnError(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OLLAMA_HOST", testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) }).URL)
	claudeTranscript(t, "one", claudeUser("one", "walrus"))
	if _, notes, code := runRecall(t, "index"); code != 0 {
		t.Fatalf("index: code %d\n%s", code, notes)
	}
	if _, notes, code := runRecall(t, "walrus"); code != 0 {
		t.Fatalf("search: code %d\n%s", code, notes)
	}
	for _, args := range [][]string{
		{"walrus"}, {"walrus", "--all"}, {"walrus", "--pretty"}, {"memory", "walrus"}, {"log"}, {"log", "--pretty"},
		{"list"}, {"list", "--pretty"}, {"index"}, {"index", "--history"}, {"index", "--history", "--pretty"},
		{"pin", "one"}, {"unpin", "one"}, {"resume", "one"}, {"summary", "one", "--cached-only"}, {"--version"},
	} {
		var notes strings.Builder
		c := &cli{stdout: fullDisk{}, stderr: &notes}
		if code := c.run(args); code != 1 || !strings.Contains(notes.String(), "recall: could not write the output: no space left on device") {
			t.Errorf("%v on a full disk: code %d, %s", args, code, notes.String())
		}
	}
	// An exit code that already says something else stays.
	var notes strings.Builder
	if code := (&cli{stdout: fullDisk{}, stderr: &notes}).run([]string{"list", "extra"}); code != 2 {
		t.Errorf("usage error: code %d, %s", code, notes.String())
	}
}
