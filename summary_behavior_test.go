package main

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ramsrib/recall-cli/internal/store"
)

func TestSummaryBatchOrderingGistsAndFailures(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	var started, active, peak atomic.Int32
	fourStarted, lateStarted := make(chan struct{}), make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := active.Add(1)
		defer active.Add(-1)
		for max := peak.Load(); n > max && !peak.CompareAndSwap(max, n); max = peak.Load() {
		}
		if started.Add(1) == 4 {
			close(fourStarted)
		}
		select {
		case <-fourStarted:
		case <-r.Context().Done():
			return
		}
		switch id := r.URL.Path[1:]; id {
		case "slow":
			select {
			case <-lateStarted:
			case <-r.Context().Done():
				return
			}
			fmt.Fprint(w, "Gist:  Slow result  \nKey points:\n- An entry.")
		case "late":
			close(lateStarted)
			fmt.Fprint(w, "Gist: Late result")
		case "fail":
			http.Error(w, "fake generation failed", http.StatusBadGateway)
		case "nogist":
			fmt.Fprint(w, "Key points:\n- Legacy shape.")
		default:
			fmt.Fprint(w, "Gist: Fast result\nOutcome: Done.")
		}
	}))
	defer server.Close()
	setupFakeCodex(t, home, server.URL)
	for _, id := range []string{"slow", "fast", "fail", "nogist", "late"} {
		claudeTranscript(t, id, claudeUser(id, id))
	}

	ids := []string{"slow", "fast", "missing", "fail", "nogist", "late", "slow"}
	args := append([]string{"summary"}, ids...)
	out, notes, code := recallCLI(t, append(args, "--gist", "--model", "fixture-model")...)
	rows := summaryLines(t, out)
	if code != 1 || len(rows) != len(ids) {
		t.Fatalf("batch summary: code %d, %s\n%s", code, out, notes)
	}
	for i, row := range rows {
		if row["session_id"] != ids[i] {
			t.Errorf("line %d: %+v, want ID %s", i, row, ids[i])
		}
		if _, has := row["summary"]; has {
			t.Errorf("gist-only includes summary: %+v", row)
		}
	}
	for i, want := range map[int]string{0: "Slow result", 1: "Fast result", 4: "", 5: "Late result", 6: "Slow result"} {
		if rows[i]["gist"] != want || rows[i]["cached"] != false || rows[i]["source"] != "claude" {
			t.Errorf("result %d = %+v", i, rows[i])
		}
	}
	for i, want := range map[int]string{2: "session \"missing\" not found", 3: "fake generation failed"} {
		if msg, _ := rows[i]["error"].(string); len(rows[i]) != 2 || !strings.Contains(msg, want) {
			t.Errorf("error line %d = %+v", i, rows[i])
		}
	}
	if started.Load() != 5 || peak.Load() != 4 {
		t.Fatalf("generation calls = %d, peak = %d, want 5 calls with 4 concurrent", started.Load(), peak.Load())
	}
	if files, chunks, err := fixtureStore(t).Counts(); err != nil || files != 0 || chunks != 0 {
		t.Fatalf("summarizing unindexed sessions wrote search index: %d files, %d chunks (%v)", files, chunks, err)
	}

	out, notes, code = recallCLI(t, "summary", "fast", "--cached-only")
	const single = `{"cached":true,"gist":"Fast result","session_id":"fast","source":"claude","summary":"Gist: Fast result\nOutcome: Done."}` + "\n"
	if code != 0 || out != single || notes != "" {
		t.Fatalf("single cached summary: code %d, %q\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "summary", "--pretty", "--cached-only", "nogist", "fast", "fail")
	if code != 0 || out != "nogist\t\nfast\tFast result\nfail\t\n" || notes != "" {
		t.Fatalf("pretty summary: code %d, %q\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "summary", "fast")
	if code != 0 || out != single || notes != "" {
		t.Fatalf("fresh cache reuse: code %d, %q\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "summary", "fast", "--model", "fixture-model", "--refresh")
	if result := summaryLines(t, out); code != 0 || len(result) != 1 || result[0]["cached"] != false || started.Load() != 6 {
		t.Fatalf("refresh: code %d, %q\n%s", code, out, notes)
	}
}

func TestResumeFindsUnindexedSession(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	path := claudeTranscript(t, "new", claudeUser("new", "Started just now."))
	out, notes, code := recallCLI(t, "resume", "new")
	row := readJSON[map[string]string](t, out)
	if code != 0 || row["path"] != path || row["cwd"] != "/tmp/fixture" ||
		row["command"] != "claude --dangerously-skip-permissions --resume new" {
		t.Fatalf("resume before indexing: code %d, %s\n%s", code, out, notes)
	}
}

func TestCachedOnlySummarySurvivesDeletedTranscript(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	const id = "gone"
	path := claudeTranscript(t, id, claudeUser(id, "Cache this discussion."))
	st := fixtureStore(t)
	if err := st.UpsertSession(store.SessionRow{Path: path, Source: "claude", SessionID: id}); err != nil {
		t.Fatal(err)
	}
	if err := st.SetSummary("claude", id, 1, "model", "Gist: Cached discussion", 2); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}

	check := func() {
		t.Helper()
		out, notes, code := recallCLI(t, "summary", id, "--cached-only", "--gist")
		const want = `{"cached":true,"gist":"Cached discussion","session_id":"gone","source":"claude"}`
		if code != 0 || strings.TrimSpace(out) != want || notes != "" {
			t.Fatalf("cached-only summary: code %d, %q\n%s", code, out, notes)
		}
	}
	check()
	if _, _, _, ok, err := st.SessionByID(id); err != nil || !ok {
		t.Fatalf("cache hit unexpectedly refreshed the registry: found %t (%v)", ok, err)
	}
	if _, notes, code := recallCLI(t, "list"); code != 0 {
		t.Fatalf("list: exit %d, %s", code, notes)
	}
	if _, _, _, ok, err := st.SessionByID(id); err != nil || ok {
		t.Fatalf("list should prune the registry row: found %t (%v)", ok, err)
	}
	check()

	// --cached-only with an explicit non-matching --model must not return model's cached summary.
	out, _, code := runRecall(t, "summary", id, "--cached-only", "--model", "other-model")
	if rows := summaryLines(t, out); code != 1 || len(rows) != 1 || rows[0]["error"] == nil {
		t.Fatalf("cached-only with non-matching model: code=%d out=%s", code, out)
	}
	out, notes, code := runRecall(t, "summary", id, "--cached-only", "--model", "model", "--gist")
	if code != 0 || !strings.Contains(out, `"cached":true`) {
		t.Fatalf("cached-only with matching model: code=%d out=%s stderr=%s", code, out, notes)
	}
}

func TestSummaryTimeoutKillsDescendantHoldingStderr(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("RECALL_SUMMARY_TIMEOUT", "150ms")
	claudeTranscript(t, "hang", claudeUser("hang", "Test hanging codex descendant."))

	// Fake codex spawns a background child inheriting stderr so WaitDelay + process-group kill are exercised.
	bin := filepath.Join(home, "codex")
	script := "#!/bin/sh\nsleep 30 &\nwait\n"
	if err := os.WriteFile(bin, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", home+string(os.PathListSeparator)+os.Getenv("PATH"))

	start := time.Now()
	out, notes, code := recallCLI(t, "summary", "hang")
	elapsed := time.Since(start)
	if code != 1 || !strings.Contains(out, "timed out") || elapsed > 5*time.Second {
		t.Fatalf("summary timeout: code=%d elapsed=%s stdout=%s stderr=%s", code, elapsed, out, notes)
	}
}

func summaryLines(t *testing.T, out string) []map[string]any {
	t.Helper()
	var rows []map[string]any
	for line := range strings.SplitSeq(strings.TrimSuffix(out, "\n"), "\n") {
		rows = append(rows, readJSON[map[string]any](t, line))
	}
	return rows
}

func setupFakeCodex(t *testing.T, home, endpoint string) {
	t.Helper()
	bin := filepath.Join(home, "codex")
	if err := os.WriteFile(bin, []byte("#!/bin/sh\nexec \"$RECALL_TEST_BINARY\" -test.run=^TestFakeCodex$ -- \"$@\"\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", home+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("RECALL_TEST_BINARY", os.Args[0])
	t.Setenv("RECALL_FAKE_CODEX", endpoint)
}

func TestFakeCodex(t *testing.T) {
	endpoint := os.Getenv("RECALL_FAKE_CODEX")
	if endpoint == "" {
		return
	}
	args := os.Args[3:]
	output := slices.Index(args, "-o")
	model := slices.Index(args, "-m")
	if len(args) == 0 || args[0] != "exec" || !slices.Contains(args, "--ephemeral") ||
		output < 0 || output+1 >= len(args) || model < 0 || model+1 >= len(args) || args[model+1] != "fixture-model" {
		t.Fatalf("unexpected codex args %v", args)
	}
	text, err := io.ReadAll(os.Stdin)
	if err != nil {
		t.Fatal(err)
	}
	id, ok := strings.CutPrefix(strings.TrimSpace(string(text)), "USER:\n")
	if !ok {
		t.Fatalf("unexpected transcript input %q", text)
	}
	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Get(endpoint + "/" + id)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		fmt.Fprint(os.Stderr, string(body))
		os.Exit(1)
	}
	if err := os.WriteFile(args[output+1], body, 0o600); err != nil {
		t.Fatal(err)
	}
	os.Exit(0)
}
