package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/klauspost/compress/zstd"
	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/search"
	"github.com/ramsrib/recall-cli/internal/store"
)

func TestIndexCodexRolloutReplacement(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	st := fixtureStore(t)
	dir := filepath.Join(home, ".codex", "sessions")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	plain := filepath.Join(dir, "rollout-fixture.jsonl")
	compressed := plain + ".zst"
	const transcript = `{"type":"session_meta","payload":{"id":"codex-fixture","source":"cli"}}
{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Find the salvia decision."}]}}
`
	encoder, err := zstd.NewWriter(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer encoder.Close()
	if err := os.WriteFile(compressed, encoder.EncodeAll([]byte(transcript), nil), 0o600); err != nil {
		t.Fatal(err)
	}
	check := func(path string) {
		t.Helper()
		out, notes, code := recallCLI(t, "index")
		if code != 0 {
			t.Fatalf("index: %d, %s\n%s", code, out, notes)
		}
		if manifest, err := st.Manifest(); err != nil || len(manifest) != 1 || manifest[path].Chunks != 1 {
			t.Fatalf("expected one indexed rollout at %s: %v (%v)", path, manifest, err)
		}
		out, notes, code = recallCLI(t, "list", "--source", "codex")
		if rows := readJSON[[]store.SessionMeta](t, out); code != 0 || len(rows) != 1 || rows[0].Path != path {
			t.Fatalf("list: %d, %s\n%s", code, out, notes)
		}
		out, notes, code = recallCLI(t, "salvia", "--mode", "lexical")
		if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 || hits[0].Path != path {
			t.Fatalf("search: %d, %s\n%s", code, out, notes)
		}
	}
	check(compressed)
	if err := os.WriteFile(plain, []byte(transcript), 0o600); err != nil {
		t.Fatal(err)
	}
	check(plain)
	if err := os.Remove(plain); err != nil {
		t.Fatal(err)
	}
	check(compressed)
	if input, _, _, err := summaryInput(st, "codex", "codex-fixture", compressed, "", true); err != nil ||
		!strings.Contains(input, "Find the salvia decision.") {
		t.Fatalf("summary input: %q (%v)", input, err)
	}

	// A truncated zstd file must be skipped, never indexed as a short/complete transcript.
	truncated := filepath.Join(dir, "rollout-truncated.jsonl.zst")
	fullZst := encoder.EncodeAll([]byte(transcript), nil)
	if err := os.WriteFile(truncated, fullZst[:len(fullZst)/2], 0o600); err != nil {
		t.Fatal(err)
	}
	out, notes, code := runRecall(t, "index")
	if code != 0 || !strings.Contains(notes, "skip ") {
		t.Fatalf("truncated zst index: code=%d stdout=%s stderr=%s", code, out, notes)
	}
	if manifest, err := st.Manifest(); err != nil || len(manifest) != 1 || manifest[compressed].Chunks != 1 {
		t.Fatalf("truncated zst should not enter manifest: %v (%v)", manifest, err)
	}
	if out, notes, code = runRecall(t, "list", "--source", "codex"); code != 0 {
		t.Fatalf("list after truncated zst: code=%d stderr=%s", code, notes)
	} else if rows := readJSON[[]store.SessionMeta](t, out); len(rows) != 1 || rows[0].Path != compressed {
		t.Fatalf("truncated zst entered sessions registry: %+v", rows)
	}
}

func TestFailedCodexZstdReplacementPreservesPlainAndValidReusesVectors(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)

	dir := filepath.Join(home, ".codex", "sessions", "2026", "12", "17")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	plain := filepath.Join(dir, "rollout-2026-12-17T00-00-00-replace-id.jsonl")
	compressed := plain + ".zst"
	const transcript = `{"timestamp":"2026-12-17T00:00:00Z","type":"session_meta","payload":{"id":"replace-id","cwd":"/w","source":"cli","timestamp":"2026-12-17T00:00:00Z"}}
{"timestamp":"2026-12-17T00:01:00Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Preserve rosemary vectors on compression."}]}}
`
	if err := os.WriteFile(plain, []byte(transcript), 0o600); err != nil {
		t.Fatal(err)
	}
	out, notes, code := runRecall(t, "index")
	if run := readJSON[store.IndexRun](t, out); code != 0 || run.Chunks != 1 || run.PendingChunks != 0 {
		t.Fatalf("initial index: code=%d stdout=%s stderr=%s", code, out, notes)
	}

	// Simulate Codex removing plain and leaving a truncated .zst file.
	encoder, err := zstd.NewWriter(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer encoder.Close()
	validZst := encoder.EncodeAll([]byte(transcript), nil)
	if err := os.Remove(plain); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(compressed, validZst[:len(validZst)/2], 0o600); err != nil {
		t.Fatal(err)
	}

	t.Setenv("OLLAMA_HOST", closedOllama(t))
	out, notes, code = runRecall(t, "index")
	if run := readJSON[store.IndexRun](t, out); code != 1 || run.Status != "error" || run.Deleted != 0 || run.TextCompletedAt != 0 {
		t.Fatalf("failed replacement should error and keep old copy: code=%d stdout=%s stderr=%s", code, out, notes)
	}
	st := fixtureStore(t)
	if manifest, err := st.Manifest(); err != nil || len(manifest) != 1 || manifest[plain].Chunks != 1 {
		t.Fatalf("plain manifest should survive failed zst replacement: %+v (%v)", manifest, err)
	}
	if _, _, path, ok, err := st.SessionByID("replace-id"); err != nil || !ok || path != plain {
		t.Fatalf("registry row lost on failed zst replacement: path=%q ok=%t (%v)", path, ok, err)
	}

	// Now write the valid compressed rollout while Ollama is STILL offline:
	// vectors from the old plain path must be reused with 0 pending chunks!
	if err := os.WriteFile(compressed, validZst, 0o600); err != nil {
		t.Fatal(err)
	}
	out, notes, code = runRecall(t, "index")
	if run := readJSON[store.IndexRun](t, out); code != 0 || run.New != 1 || run.Deleted != 1 || run.PendingChunks != 0 {
		t.Fatalf("valid zst conversion did not reuse vectors offline: code=%d stdout=%s stderr=%s", code, out, notes)
	}
	if manifest, err := st.Manifest(); err != nil || len(manifest) != 1 || manifest[compressed].Chunks != 1 {
		t.Fatalf("manifest after valid conversion = %+v (%v)", manifest, err)
	}
	if rows, err := st.Candidates(store.Filter{}, embed.DefaultModel); err != nil || len(rows) != 1 || rows[0].Path != compressed {
		t.Fatalf("reused semantic candidates = %+v (%v)", rows, err)
	}
}

func TestCodexUpgradeReparsesForkAndReusesVectors(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	t.Setenv("OLLAMA_HOST", closedOllama(t))

	dir := filepath.Join(home, ".codex", "sessions", "2026", "12", "17")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "rollout-2026-12-17T00-00-00-child-fork.jsonl")
	const transcript = `{"timestamp":"2026-12-17T00:00:00Z","type":"session_meta","payload":{"id":"child-fork","cwd":"/child","source":"cli","timestamp":"2026-12-17T00:00:00Z"}}
{"timestamp":"2026-12-17T00:00:10Z","type":"session_meta","payload":{"id":"parent-orig","cwd":"/parent","source":"cli","timestamp":"2026-12-01T00:00:00Z"}}
{"timestamp":"2026-12-17T05:00:00Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Forked thyme question."}]}}
`
	if err := os.WriteFile(path, []byte(transcript), 0o600); err != nil {
		t.Fatal(err)
	}
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	st := fixtureStore(t)
	// Seed a legacy v0.2.0 manifest + cursor (no parse_version) that attributed
	// the chunk to parent-orig with the parent's old timestamp.
	legacyCursor := fmt.Sprintf(`{"offset":%d,"prefix_hash":"old","session_id":"parent-orig","project":"/parent","ts":1764547200,"mtime_ns":%d,"size":%d,"indexed_at":1,"chunks":1}`,
		fi.Size(), fi.ModTime().UnixNano(), fi.Size())
	if err := st.ReplaceFile(store.FileUpdate{
		Path: path, Source: "codex", EmbedModel: embed.DefaultModel,
		MtimeNs: fi.ModTime().UnixNano(), Size: fi.Size(), IndexedAt: 1, Cursor: legacyCursor,
		Chunks: []store.Chunk{{
			Source: "codex", SessionID: "parent-orig", Project: "/parent", Ts: 1764547200,
			Role: "user", Text: "Forked thyme question.", Embedding: []float32{1, 0},
		}},
	}, false); err != nil {
		t.Fatal(err)
	}

	out, notes, code := runRecall(t, "index")
	if run := readJSON[store.IndexRun](t, out); code != 0 || run.Changed != 1 || run.PendingChunks != 0 {
		t.Fatalf("upgrade reparse: code=%d stdout=%s stderr=%s", code, out, notes)
	}
	out, notes, code = runRecall(t, "thyme", "--mode", "lexical")
	hits := readJSON[[]search.Result](t, out)
	wantTs := time.Date(2026, 12, 17, 5, 0, 0, 0, time.UTC).Unix()
	if code != 0 || len(hits) != 1 || hits[0].SessionID != "child-fork" || hits[0].Project != "/child" || hits[0].Ts != wantTs {
		t.Fatalf("upgraded fork hit = %+v (code=%d stderr=%s)", hits, code, notes)
	}
}

func TestIndexAndSearchAcrossOllamaOutage(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	path := claudeTranscript(t, "session", claudeUser("session", "Discuss the indigo migration."))
	st := fixtureStore(t)
	old := time.Now().Add(-26 * time.Hour).Unix()
	for _, r := range []store.IndexRun{
		{StartedAt: old, Status: "ok", TextCompletedAt: old},
		{StartedAt: old + 5, Status: "interrupted"},
		{StartedAt: old + 10, Status: "locked"},
	} {
		if err := st.LogIndexRun(&r); err != nil {
			t.Fatal(err)
		}
	}
	_, notes, code := recallCLI(t, "indigo", "--mode", "lexical")
	if code != 0 || !strings.Contains(notes, "index last updated 26h ago; newer sessions are missing (run: recall index)") {
		t.Fatalf("stale search: code %d, %s", code, notes)
	}

	out, notes, code := recallCLI(t, "index")
	run := readJSON[store.IndexRun](t, out)
	if code != 0 || run.Status != "ok" || run.TextCompletedAt == 0 || run.New != 1 || run.Chunks != 0 ||
		run.PendingChunks != 1 || !strings.Contains(run.EmbedError, "ollama unreachable") ||
		!strings.Contains(notes, "1 chunk waiting for embeddings: ollama unreachable") {
		t.Fatalf("offline index: code %d, %s\n%s", code, out, notes)
	}
	if models, err := st.ModelCounts(); err != nil || !reflect.DeepEqual(models, map[string]int{"(unknown)": 1}) {
		t.Fatalf("offline models = %v (%v)", models, err)
	}
	if n, err := st.FilesNotOnModel(embed.DefaultModel); err != nil || n != 1 {
		t.Fatalf("incomplete files = %d (%v)", n, err)
	}

	lexical, notes, code := recallCLI(t, "indigo", "--mode", "lexical")
	hits := readJSON[[]search.Result](t, lexical)
	if code != 0 || len(hits) != 1 || hits[0].Path != path ||
		!strings.Contains(notes, "1 chunk not yet embedded; newest sessions match by keyword only") ||
		strings.Contains(notes, "index last updated") {
		t.Fatalf("offline lexical: code %d, %s\n%s", code, lexical, notes)
	}
	out, notes, code = recallCLI(t, "indigo")
	if code != 0 || out != lexical || strings.Count(notes, "falling back to lexical search") != 1 {
		t.Fatalf("offline hybrid: code %d, %s\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "indigo", "--mode", "semantic")
	if code != 1 || out != "" || !strings.Contains(notes, "ollama unreachable") || strings.Contains(notes, "falling back") {
		t.Fatalf("offline semantic: code %d, %s\n%s", code, out, notes)
	}
	_, notes, code = recallCLI(t, "indigo migration", "--all")
	if code != 0 || !strings.Contains(notes, "not yet embedded") {
		t.Fatalf("offline --all: code %d, %s", code, notes)
	}

	server := testOllama(t, func(model string, texts []string) [][]float32 {
		return makeVectors(texts)
	})
	t.Setenv("OLLAMA_HOST", server.URL)
	out, notes, code = recallCLI(t, "index")
	run = readJSON[store.IndexRun](t, out)
	if code != 0 || run.Status != "ok" || run.New != 0 || run.Changed != 0 || run.Appended != 0 ||
		run.Remodeled != 1 || run.Chunks != 1 || run.PendingChunks != 0 || run.EmbedError != "" {
		t.Fatalf("online index: code %d, %s\n%s", code, out, notes)
	}
	if models, err := st.ModelCounts(); err != nil || !reflect.DeepEqual(models, map[string]int{embed.DefaultModel: 1}) {
		t.Fatalf("online models = %v (%v)", models, err)
	}
	if n, err := st.FilesNotOnModel(embed.DefaultModel); err != nil || n != 0 {
		t.Fatalf("online incomplete files = %d (%v)", n, err)
	}
	out, notes, code = recallCLI(t, "indigo", "--mode", "semantic")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 || notes != "" {
		t.Fatalf("online semantic: code %d, %s\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "index", "--history")
	history := readJSON[[]store.IndexRun](t, out)
	if code != 0 || len(history) != 5 || history[0].PendingChunks != 0 ||
		history[1].PendingChunks != 1 || history[1].EmbedError == "" {
		t.Fatalf("history: code %d, %s\n%s", code, out, notes)
	}
}

func TestIndexReusesExactTextInSameFile(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	a, b, c := "test\x00embedded", "other transcript lavender", "entirely new primrose"
	path := claudeTranscript(t, "a", claudeUser("a", a))
	claudeTranscript(t, "b", claudeUser("b", b))
	requests := make(chan []string, 16)
	server := testOllama(t, func(_ string, texts []string) [][]float32 {
		requests <- texts
		return makeVectors(texts)
	})
	t.Setenv("OLLAMA_HOST", server.URL)
	run := func(args ...string) store.IndexRun {
		t.Helper()
		out, notes, code := recallCLI(t, append([]string{"index"}, args...)...)
		if code != 0 {
			t.Fatalf("index: code %d, %s\n%s", code, out, notes)
		}
		return readJSON[store.IndexRun](t, out)
	}
	assertRequests := func(expected ...[]string) {
		t.Helper()
		var got [][]string
		for len(requests) > 0 {
			got = append(got, <-requests)
		}
		if !reflect.DeepEqual(got, expected) {
			t.Fatalf("embedding requests = %v, want %v", got, expected)
		}
	}
	if r := run(); r.New != 2 || r.Chunks != 2 {
		t.Fatalf("initial run = %+v", r)
	}
	assertRequests([]string{a}, []string{b})

	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, err = f.WriteString(claudeUser("a", a) + claudeUser("a", c))
	_ = f.Close()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	if r := run(); r.Appended != 1 || r.Chunks != 0 || r.PendingChunks != 1 {
		t.Fatalf("offline append should reuse the NUL-containing chunk: %+v", r)
	}
	assertRequests()
	t.Setenv("OLLAMA_HOST", server.URL)
	if r := run(); r.Remodeled != 1 || r.Chunks != 1 || r.PendingChunks != 0 {
		t.Fatalf("catch-up after append = %+v", r)
	}
	assertRequests([]string{c})

	claudeTranscript(t, "a", claudeUser("a", a)+claudeUser("a", b))
	if r := run(); r.Changed != 1 || r.Chunks != 1 {
		t.Fatalf("rewrite run = %+v", r)
	}
	assertRequests([]string{b})

	st := fixtureStore(t)
	before, err := st.Manifest()
	if err != nil {
		t.Fatal(err)
	}
	otherModel := "qwen3-embedding:switched"
	if r := run("--model", otherModel); r.Remodeled != 2 || r.Changed != 0 || r.Chunks != 3 {
		t.Fatalf("model switch = %+v", r)
	}
	assertRequests([]string{a, b}, []string{b})
	after, err := st.Manifest()
	if err != nil {
		t.Fatal(err)
	}
	for path, old := range before {
		current := after[path]
		if current.EmbedModel != otherModel || current.Cursor != old.Cursor || current.IndexedAt != old.IndexedAt {
			t.Errorf("model switch rewrote the text manifest: before %+v, after %+v", old, current)
		}
	}
}

func TestIndexInterruptKeepsTextAndCompletedBatches(t *testing.T) {
	t.Run("Ctrl-C", func(t *testing.T) { testInterruptedModelSwitch(t, false) })
	t.Run("hard kill", func(t *testing.T) { testInterruptedModelSwitch(t, true) })
}

func testInterruptedModelSwitch(t *testing.T, hardKill bool) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	var transcript strings.Builder
	var chunks []store.Chunk
	for i := range 65 {
		msg := fmt.Sprintf("Progress marker %d.", i)
		transcript.WriteString(claudeUser("batch", msg))
		chunks = append(chunks, store.Chunk{Source: "claude", SessionID: "batch", Text: msg, Embedding: []float32{0, 1}})
	}
	path := claudeTranscript(t, "batch", transcript.String())
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	st := fixtureStore(t)
	u := store.FileUpdate{Path: path, Source: "claude", EmbedModel: "old-model",
		MtimeNs: info.ModTime().UnixNano(), Size: info.Size(), Chunks: chunks}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	if err := st.SetMeta("embed_model", u.EmbedModel); err != nil {
		t.Fatal(err)
	}

	secondBatch := make(chan struct{})
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Input []string }
		_ = json.NewDecoder(r.Body).Decode(&body)
		if len(body.Input) == 1 {
			close(secondBatch)
			<-release
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"embeddings": makeVectors(body.Input)})
	}))
	defer server.Close()
	defer close(release)
	t.Setenv("OLLAMA_HOST", server.URL)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	cmd := recallCommand(ctx, "index")
	var out, notes bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &notes
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case <-secondBatch:
	case err := <-done:
		t.Fatalf("index exited before second batch: %v\n%s", err, notes.String())
	case <-ctx.Done():
		t.Fatal("index never reached second batch")
	}

	completed, err := st.LastTextUpdate()
	if err != nil || completed == 0 {
		t.Fatalf("text completion during pass 2 = %d (%v)", completed, err)
	}
	if n, err := st.PendingChunks(embed.DefaultModel); err != nil || n != 1 {
		t.Fatalf("pending during second batch = %d (%v)", n, err)
	}
	if n, err := st.FilesNotOnModel(embed.DefaultModel); err != nil || n != 1 {
		t.Fatalf("partially embedded files = %d (%v)", n, err)
	}
	locked, _, code := recallCLI(t, "index")
	if r := readJSON[store.IndexRun](t, locked); code != exitLocked || r.Status != "locked" || r.PendingChunks != 1 {
		t.Fatalf("overlapping index: code %d, %+v", code, r)
	}
	if runs, err := st.RecentIndexRuns(10); err != nil || len(runs) != 2 ||
		runs[0].Status != "locked" || runs[0].PendingChunks != 1 ||
		runs[1].Status != "running" || runs[1].TextCompletedAt != completed ||
		runs[1].PendingChunks != 1 || runs[1].Chunks != 64 {
		t.Fatalf("active checkpoint and lock refusal = %+v (%v)", runs, err)
	}
	signal, wantCode := os.Interrupt, 130
	if hardKill {
		signal, wantCode = os.Kill, -1
	}
	if err := cmd.Process.Signal(signal); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err == nil || cmd.ProcessState.ExitCode() != wantCode {
		t.Fatalf("interrupted index: %v\n%s", err, notes.String())
	}
	if !hardKill {
		run := readJSON[store.IndexRun](t, out.String())
		if run.Status != "interrupted" || run.Chunks != 64 || run.PendingChunks != 1 || run.TextCompletedAt != completed ||
			run.Skipped != 0 || run.Remodeled != 1 || len(run.Files) != 1 || run.Files[0].How != "remodeled" || run.Files[0].Chunks != 64 {
			t.Fatalf("interrupted run = %+v", run)
		}
	}

	recovery := testOllama(t, func(_ string, texts []string) [][]float32 {
		if len(texts) != 1 || texts[0] != "Progress marker 64." {
			t.Errorf("recovery embedded %q", texts)
		}
		return makeVectors(texts)
	})
	t.Setenv("OLLAMA_HOST", recovery.URL)
	result, _, code := recallCLI(t, "index")
	run := readJSON[store.IndexRun](t, result)
	if code != 0 || run.Chunks != 1 || run.PendingChunks != 0 {
		t.Fatalf("recovered index: code %d, %+v", code, run)
	}
	outHistory, notesHistory, code := recallCLI(t, "index", "--history")
	history := readJSON[[]store.IndexRun](t, outHistory)
	if code != 0 || len(history) != 3 {
		t.Fatalf("index history: code %d, %s\n%s", code, outHistory, notesHistory)
	}
	previous := history[2]
	if previous.Status != "interrupted" || previous.PendingChunks != 1 || previous.TextCompletedAt != completed {
		t.Fatalf("reconciled checkpoint = %+v", previous)
	}
	if hardKill && !strings.Contains(previous.Error, "before recording completion") {
		t.Fatalf("abandoned checkpoint has no diagnostic: %+v", previous)
	}
	if previous.Chunks != 64 || previous.Skipped != 0 || previous.Remodeled != 1 ||
		len(previous.Files) != 1 || previous.Files[0].How != "remodeled" || previous.Files[0].Chunks != 64 {
		t.Fatalf("history lost the partial file classification: %+v", previous)
	}
}

func TestLockedIndexReadsPendingCountWhileSQLiteWriterIsHeld(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	st := fixtureStore(t)
	if err := st.ReplaceFile(store.FileUpdate{Path: "/fixture", Source: "claude", Chunks: []store.Chunk{
		{Source: "claude", SessionID: "fixture", Text: "Pending"},
	}}, false); err != nil {
		t.Fatal(err)
	}
	unlock, _, err := lockIndex()
	if err != nil || unlock == nil {
		t.Fatalf("fixture index lock: %v", err)
	}
	defer unlock()
	db := rawIndexDB(t)
	tx, err := db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback()
	if _, err := tx.Exec("UPDATE chunks SET embed_model=?", embed.DefaultModel); err != nil {
		t.Fatal(err)
	}

	out, notes, code := recallCLI(t, "index")
	if r := readJSON[store.IndexRun](t, out); code != exitLocked || r.Status != "locked" || r.PendingChunks != 1 {
		t.Fatalf("locked run should read committed debt while a writer is active: %d, %s\n%s", code, out, notes)
	}
}

func TestLockedUpgradeRepairsVectorCommittedAfterSearchOpensStore(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	path := claudeTranscript(t, "legacy", claudeUser("legacy", "Legacy foxglove."))
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	st := fixtureStore(t)
	u := store.FileUpdate{Path: path, Source: "claude", EmbedModel: embed.DefaultModel,
		MtimeNs: fi.ModTime().UnixNano(), Size: fi.Size(), Chunks: []store.Chunk{{
			Source: "claude", SessionID: "legacy", Text: "Legacy foxglove.", Embedding: []float32{1, 0},
		}}}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	db := rawIndexDB(t)
	// Simulate an installation where the original migration prematurely ran.
	if _, err := db.Exec("INSERT INTO meta(key,value) VALUES('empty_embeddings_repaired','1')"); err != nil {
		t.Fatal(err)
	}

	unlock, _, err := lockIndex()
	if err != nil || unlock == nil {
		t.Fatalf("fixture index lock: %v", err)
	}
	defer unlock()
	out, notes, code := recallCLI(t, "foxglove", "--mode", "lexical")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 {
		t.Fatalf("search during legacy run: %d, %s\n%s", code, out, notes)
	}
	var markers, id int64
	if err := db.QueryRow("SELECT COUNT(*) FROM meta WHERE key='empty_embeddings_repaired_under_lock'").Scan(&markers); err != nil || markers != 0 {
		t.Fatalf("search consumed the locked repair: %d (%v)", markers, err)
	}
	if err := db.QueryRow("SELECT id FROM chunks").Scan(&id); err != nil {
		t.Fatal(err)
	}
	// The legacy index receives an empty embedding from Ollama and commits it
	// only after the new search opened the database.
	if _, err := db.Exec("UPDATE chunks SET embedding=X'' WHERE id=?", id); err != nil {
		t.Fatal(err)
	}
	unlock()

	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	out, notes, code = recallCLI(t, "index")
	if r := readJSON[store.IndexRun](t, out); code != 0 || r.Remodeled != 1 || r.Chunks != 1 || r.PendingChunks != 0 {
		t.Fatalf("new index did not repair the late empty vector: %d, %s\n%s", code, out, notes)
	}
	rows, err := st.Candidates(store.Filter{}, embed.DefaultModel)
	if err != nil || len(rows) != 1 || rows[0].ID != id || !reflect.DeepEqual(rows[0].Embedding, []float32{1, 0}) {
		t.Fatalf("repaired rows = %+v (%v)", rows, err)
	}
}

func TestIndexNormalizesBareOllamaHost(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", strings.TrimPrefix(server.URL, "http://"))
	claudeTranscript(t, "bare-host", claudeUser("bare-host", "Embeds using a bare host."))
	out, notes, code := recallCLI(t, "index")
	if r := readJSON[store.IndexRun](t, out); code != 0 || r.Host != server.URL || r.Chunks != 1 || r.PendingChunks != 0 {
		t.Fatalf("bare host index: code %d, %s\n%s", code, out, notes)
	}
}

func TestIndexDistinguishesBadOllamaConfigFromOutage(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	t.Setenv("OLLAMA_HOST", "ftp://localhost:11434")
	claudeTranscript(t, "bad-host", claudeUser("bad-host", "Still searchable when the host is invalid."))
	out, notes, code := recallCLI(t, "index")
	r := readJSON[store.IndexRun](t, out)
	if code != 1 || r.Status != "error" || r.PendingChunks != 1 || r.TextCompletedAt == 0 ||
		!strings.Contains(r.EmbedError, "invalid OLLAMA_HOST") || strings.Contains(notes, "ollama unreachable") {
		t.Fatalf("invalid host index: code %d, %s\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "searchable", "--mode", "lexical")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 {
		t.Fatalf("text pass with invalid host: code %d, %s\n%s", code, out, notes)
	}

	tls := httptest.NewTLSServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	defer tls.Close()
	t.Setenv("OLLAMA_HOST", tls.URL)
	out, notes, code = recallCLI(t, "index")
	r = readJSON[store.IndexRun](t, out)
	if code != 1 || r.Status != "error" || r.PendingChunks != 1 ||
		!strings.Contains(r.EmbedError, "certificate") || strings.Contains(notes, "ollama unreachable") {
		t.Fatalf("untrusted TLS index: code %d, %s\n%s", code, out, notes)
	}
}

func TestLockRefusalIsLoggedBeforeHistorySchemaUpgrade(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	host := closedOllama(t)
	t.Setenv("OLLAMA_HOST", host)
	fixtureStore(t)
	db := rawIndexDB(t)
	if _, err := db.Exec("DROP TABLE index_runs"); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(`CREATE TABLE index_runs (
		id INTEGER PRIMARY KEY, started_at INTEGER NOT NULL,
		duration_ms INTEGER NOT NULL, embed_ms INTEGER NOT NULL, status TEXT NOT NULL, error TEXT,
		model TEXT NOT NULL, host TEXT NOT NULL, interactive INTEGER NOT NULL,
		n_new INTEGER NOT NULL, n_appended INTEGER NOT NULL, n_changed INTEGER NOT NULL,
		n_remodeled INTEGER NOT NULL, n_skipped INTEGER NOT NULL, n_deleted INTEGER NOT NULL,
		chunks INTEGER NOT NULL, files TEXT)`); err != nil {
		t.Fatal(err)
	}
	unlock, _, err := lockIndex()
	if err != nil || unlock == nil {
		t.Fatalf("fixture index lock: %v", err)
	}
	defer unlock()

	out, notes, code := recallCLI(t, "index")
	if r := readJSON[store.IndexRun](t, out); code != exitLocked || r.Status != "locked" {
		t.Fatalf("legacy lock refusal: %d, %s\n%s", code, out, notes)
	}
	var status, loggedHost, model string
	err = db.QueryRow("SELECT status, host, model FROM index_runs").Scan(&status, &loggedHost, &model)
	if err != nil || status != "locked" || loggedHost != host || model != embed.DefaultModel {
		t.Fatalf("legacy history row = %q, %q, %q (%v)", status, loggedHost, model, err)
	}
	var columns int
	err = db.QueryRow(`SELECT COUNT(*) FROM pragma_table_info('index_runs')
		WHERE name IN ('pending_chunks','embed_error','text_completed_at')`).Scan(&columns)
	if err != nil || columns != 0 {
		t.Fatalf("refused run should leave the legacy schema intact: %d new columns (%v)", columns, err)
	}
}
