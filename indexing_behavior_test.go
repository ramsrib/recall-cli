package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/klauspost/compress/zstd"
	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/search"
	"github.com/ramsrib/recall-cli/internal/store"
)

// currentCursor marks a fixture file as already parsed with the current rules
// (currentParseVersion in internal/index), so an unchanged file is skipped.
const currentCursor = `{"parse_version":3}`

func defaultDoc(text string) string { return "title: none | text: " + text }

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
	claudeTranscript(t, "healthy", claudeUser("healthy", "Indexed beside the truncated file."))
	out, notes, code := runRecall(t, "index")
	if run := readJSON[store.IndexRun](t, out); code != 1 || run.Status != "error" || run.TextCompletedAt != 0 || run.New != 1 ||
		!strings.Contains(notes, "skip ") || !strings.Contains(run.Error, "could not read ~/.codex/sessions/rollout-truncated.jsonl.zst") {
		t.Fatalf("truncated zst index: code=%d stdout=%s stderr=%s", code, out, notes)
	}
	if manifest, err := st.Manifest(); err != nil || len(manifest) != 2 || manifest[compressed].Chunks != 1 {
		t.Fatalf("truncated zst should not enter manifest: %v (%v)", manifest, err)
	}
	if out, notes, code = runRecall(t, "list", "--source", "codex"); code != 0 {
		t.Fatalf("list after truncated zst: code=%d stderr=%s", code, notes)
	} else if rows := readJSON[[]store.SessionMeta](t, out); len(rows) != 1 || rows[0].Path != compressed {
		t.Fatalf("truncated zst entered sessions registry: %+v", rows)
	}

	// Once the file is whole, the next pass is complete.
	if err := os.WriteFile(truncated, fullZst, 0o600); err != nil {
		t.Fatal(err)
	}
	out, notes, code = runRecall(t, "index")
	if run := readJSON[store.IndexRun](t, out); code != 0 || run.New != 1 || run.TextCompletedAt == 0 {
		t.Fatalf("repaired zst index: code=%d stdout=%s stderr=%s", code, out, notes)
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
	assertRequests([]string{defaultDoc(a)}, []string{defaultDoc(b)})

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
	assertRequests([]string{defaultDoc(c)})

	claudeTranscript(t, "a", claudeUser("a", a)+claudeUser("a", b))
	if r := run(); r.Changed != 1 || r.Chunks != 1 {
		t.Fatalf("rewrite run = %+v", r)
	}
	assertRequests([]string{defaultDoc(b)})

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
		MtimeNs: info.ModTime().UnixNano(), Size: info.Size(), Cursor: `{"parse_version":3}`, Chunks: chunks}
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
		if len(texts) != 1 || texts[0] != defaultDoc("Progress marker 64.") {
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
		MtimeNs: fi.ModTime().UnixNano(), Size: fi.Size(), Cursor: `{"parse_version":3}`, Chunks: []store.Chunk{{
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

func TestHistoryKeepsWhatAPlainServerSaid(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	claudeTranscript(t, "one", claudeUser("one", "walrus"))
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "model requires more memory", http.StatusInternalServerError)
	}))
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)
	for range 2 { // the second run would clean the first one
		if _, notes, code := runRecall(t, "index"); code != 1 {
			t.Fatalf("index: code %d\n%s", code, notes)
		}
	}
	out, _, _ := runRecall(t, "index", "--history")
	for _, run := range readJSON[[]store.IndexRun](t, out) {
		if !strings.Contains(run.EmbedError, "model requires more memory") {
			t.Errorf("history lost the server's explanation: %q", run.EmbedError)
		}
	}
}

func TestLockRefusalKeepsThePendingCountOnTheLastSchema(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	claudeTranscript(t, "one", claudeUser("one", "walrus"))
	if _, notes, code := runRecall(t, "index"); code != 0 {
		t.Fatalf("index: code %d\n%s", code, notes)
	}
	db := rawIndexDB(t)
	agyExec(t, db, `DELETE FROM index_runs`)
	agyExec(t, db, `ALTER TABLE index_runs DROP COLUMN credential_free`)
	path, err := store.DefaultPath()
	if err != nil {
		t.Fatal(err)
	}
	store.RecordLockedRun(path, &store.IndexRun{Status: "locked", Model: embed.DefaultModel}, true, false)
	var pending int
	if err := db.QueryRow(`SELECT pending_chunks FROM index_runs WHERE status='locked'`).Scan(&pending); err != nil || pending != 1 {
		t.Errorf("logged pending count = %d (%v), want 1", pending, err)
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
		WHERE name IN ('pending_chunks','embed_error','text_completed_at','credential_free')`).Scan(&columns)
	if err != nil || columns != 0 {
		t.Fatalf("refused run should leave the legacy schema intact: %d new columns (%v)", columns, err)
	}
}

func TestIndexUpgradesUnversionedChunksOnce(t *testing.T) {
	const question, answer = "Why did the trellis lean?", "The fuchsia outgrew its support."
	const boilerplate = "<system-reminder>\nInjected wisteria boilerplate.\n</system-reminder>\n"
	const kept = "A longer note about moving the begonia, with enough detail that it stays in a chunk of its own after the upgrade: water it weekly."
	const started = "2026-10-01T08:00:00Z"
	const appended = "Finally, label the hellebore."
	startedTs, sentTs := int64(1790841600), int64(1790845200)

	codexMessage := func(role, text string) string {
		return fmt.Sprintf(`{"type":"response_item","timestamp":"2026-10-01T09:00:00Z","payload":{"type":"message","role":%q,"content":[{"type":"input_text","text":%q}]}}`,
			role, text) + "\n"
	}
	codexHeader := fmt.Sprintf(`{"type":"session_meta","timestamp":%q,"payload":{"id":"codex-old","timestamp":%q,"cwd":"/tmp/fixture"}}`,
		started, started) + "\n"
	claudeAnswer := strings.Replace(strings.Replace(claudeUser("claude-old", answer),
		`"type":"user"`, `"type":"assistant"`, 1), `"role":"user"`, `"role":"assistant"`, 1)

	for _, grown := range []bool{false, true} {
		t.Run(map[bool]string{false: "unchanged", true: "grown"}[grown], func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
			t.Setenv("CLAUDE_CODE_SESSION_ID", "")
			requests := make(chan []string, 16)
			server := testOllama(t, func(_ string, texts []string) [][]float32 {
				requests <- texts
				return makeVectors(texts)
			})
			t.Setenv("OLLAMA_HOST", server.URL)

			claudeBody := claudeUser("claude-old", boilerplate+question) + claudeAnswer + claudeUser("claude-old", kept)
			claudePath := claudeTranscript(t, "claude-old", claudeBody)
			codexBody := codexHeader + codexMessage("user", kept)
			codexPath := filepath.Join(os.Getenv("HOME"), ".codex", "sessions", "rollout-old.jsonl")
			if err := os.MkdirAll(filepath.Dir(codexPath), 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(codexPath, []byte(codexBody), 0o600); err != nil {
				t.Fatal(err)
			}

			st := fixtureStore(t)
			if err := st.SetMeta("embed_model", embed.DefaultModel); err != nil {
				t.Fatal(err)
			}
			// Distinct from what the test server returns, so a reused vector shows.
			oldVector := []float32{0, 1}
			legacy := func(path, source, session, body string, ts int64, texts ...string) {
				t.Helper()
				info, err := os.Stat(path)
				if err != nil {
					t.Fatal(err)
				}
				mtime, size := info.ModTime().UnixNano(), info.Size()
				// A cursor exactly as v0.3.0 wrote it (unversioned for Claude,
				// parse_version=2 for Codex), so only the version bump tells it apart.
				cursorMap := map[string]any{
					"offset": size, "prefix_hash": fmt.Sprintf("%x", sha256.Sum256([]byte(body))),
					"session_id": session, "project": "/tmp/fixture", "title": "Old title",
					"mtime_ns": mtime, "size": size, "indexed_at": 1, "chunks": len(texts),
				}
				if source == "codex" {
					cursorMap["parse_version"] = 2
				}
				cursor, err := json.Marshal(cursorMap)
				if err != nil {
					t.Fatal(err)
				}
				u := store.FileUpdate{Path: path, Source: source, EmbedModel: embed.DefaultModel,
					MtimeNs: mtime, Size: size, IndexedAt: 1, Cursor: string(cursor)}
				for _, text := range texts {
					u.Chunks = append(u.Chunks, store.Chunk{Source: source, SessionID: session, Project: "/tmp/fixture",
						Title: "Old title", Role: "user", Ts: ts, Text: text, Embedding: oldVector})
				}
				if err := st.ReplaceFile(u, false); err != nil {
					t.Fatal(err)
				}
				if err := st.UpsertSession(store.SessionRow{Path: path, Source: source, SessionID: session,
					Title: "Old title", MsgCount: 99, MtimeNs: mtime, Size: size}); err != nil {
					t.Fatal(err)
				}
			}
			legacy(claudePath, "claude", "claude-old", claudeBody, startedTs, boilerplate+question, answer, kept)
			legacy(codexPath, "codex", "codex-old", codexBody, startedTs, kept)
			if _, err := rawIndexDB(t).Exec("UPDATE sessions SET title_version=2"); err != nil {
				t.Fatal(err)
			}

			wantClaude, wantEmbedded := []string{question + "\n\n" + answer, kept}, []string{defaultDoc(question + "\n\n" + answer)}
			if grown {
				f, err := os.OpenFile(claudePath, os.O_WRONLY|os.O_APPEND, 0)
				if err != nil {
					t.Fatal(err)
				}
				_, err = f.WriteString(claudeUser("claude-old", appended))
				_ = f.Close()
				if err != nil {
					t.Fatal(err)
				}
				wantClaude, wantEmbedded = append(wantClaude, appended), append(wantEmbedded, defaultDoc(appended))
			}

			index := func() store.IndexRun {
				t.Helper()
				out, notes, code := recallCLI(t, "index")
				if code != 0 {
					t.Fatalf("index: code %d, %s\n%s", code, out, notes)
				}
				return readJSON[store.IndexRun](t, out)
			}
			// Both files are replaced, even the grown one whose old cursor is valid.
			if r := index(); r.Changed != 2 || r.Appended != 0 || r.Skipped != 0 || r.Chunks != len(wantEmbedded) || r.PendingChunks != 0 {
				t.Fatalf("first pass after the upgrade = %+v", r)
			}
			if got := <-requests; !reflect.DeepEqual(got, wantEmbedded) || len(requests) != 0 {
				t.Fatalf("upgrade embedded %q, want only the new text %q", got, wantEmbedded)
			}

			rows, err := st.Candidates(store.Filter{}, embed.DefaultModel)
			if err != nil {
				t.Fatal(err)
			}
			stored := map[string][]string{}
			for _, r := range rows {
				stored[r.Source] = append(stored[r.Source], r.Text)
				if reused := reflect.DeepEqual(r.Embedding, oldVector); reused != (r.Text == kept) {
					t.Errorf("%s chunk %q: reused its vector = %v", r.Source, r.Text, reused)
				}
				if r.Source == "codex" && r.Ts != sentTs {
					t.Errorf("codex chunk timestamp = %d, want the message's own %d", r.Ts, sentTs)
				}
			}
			if want := map[string][]string{"claude": wantClaude, "codex": {kept}}; !reflect.DeepEqual(stored, want) {
				t.Fatalf("chunks after the upgrade = %q, want %q", stored, want)
			}
			if hits, err := st.Lexical("wisteria", store.Filter{}, 10); err != nil || len(hits) != 0 {
				t.Fatalf("boilerplate is still searchable: %+v (%v)", hits, err)
			}
			if title, ok := st.SessionTitle(claudePath); !ok || title != question {
				t.Errorf("registry title = %q (%v), want it refreshed to %q", title, ok, question)
			}
			sessions, err := st.ListSessions(store.Filter{})
			if err != nil || len(sessions) != 2 {
				t.Fatalf("sessions = %+v (%v)", sessions, err)
			}
			for _, s := range sessions {
				if s.MsgCount == 99 {
					t.Errorf("%s kept its old message count", s.SessionID)
				}
			}

			if r := index(); r.Skipped != 2 || r.Changed != 0 || r.Appended != 0 || r.Chunks != 0 {
				t.Fatalf("second pass = %+v, want both files skipped", r)
			}
			if len(requests) != 0 {
				t.Fatalf("second pass embedded %q", <-requests)
			}
		})
	}
}

func TestIndexEmbedsInteractiveFirstAndExecOnlyOnRequest(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	const execText = "automation heliotrope"
	const question = "why heliotrope?"
	const answer = "Here is the explanation."
	const interactiveText = question + "\n\n" + answer
	// Path order alone would send the exec transcript first.
	claudeTranscript(t, "a-exec", strings.Replace(claudeUser("a-exec", execText),
		`{"type":`, `{"entrypoint":"sdk","type":`, 1))
	claudeTranscript(t, "z-interactive", claudeUser("z-interactive", question)+
		fmt.Sprintf(`{"type":"assistant","sessionId":"z-interactive","cwd":"/tmp/fixture","message":{"role":"assistant","content":%q}}`+"\n", answer)+
		`{"type":"ai-title","aiTitle":"Garden planning"}`+"\n")
	requests := make(chan []string, 8)
	server := testOllama(t, func(_ string, texts []string) [][]float32 {
		requests <- texts
		return makeVectors(texts)
	})
	t.Setenv("OLLAMA_HOST", server.URL)
	checkRun := func(wantRequests [][]string, args ...string) {
		t.Helper()
		out, notes, code := recallCLI(t, append([]string{"index"}, args...)...)
		run := readJSON[store.IndexRun](t, out)
		if code != 0 || run.Status != "ok" || run.PendingChunks != 0 || run.Chunks != len(wantRequests) ||
			strings.Contains(notes, "waiting for embeddings") || strings.Contains(notes, "bring the remaining files") {
			t.Fatalf("index %v: code %d, %s\n%s", args, code, out, notes)
		}
		var got [][]string
		for len(requests) > 0 {
			got = append(got, <-requests)
		}
		if !reflect.DeepEqual(got, wantRequests) {
			t.Fatalf("index %v sent %q, want %q", args, got, wantRequests)
		}
	}
	interactive := []string{defaultDoc(interactiveText)}
	checkRun([][]string{interactive})
	st := fixtureStore(t)
	if n, err := st.PendingChunksAll(embed.DefaultModel, true); err != nil || n != 1 {
		t.Fatalf("all pending chunks after default index = %d (%v)", n, err)
	}
	if n, err := st.FilesNotOnModel(embed.DefaultModel); err != nil || n != 0 {
		t.Fatalf("incomplete interactive sessions = %d (%v)", n, err)
	}
	for _, tc := range []struct {
		n    int
		args []string
	}{
		{1, []string{"--mode", "lexical"}},
		{2, []string{"--mode", "lexical", "--include-exec"}},
		{1, []string{"--all"}},
		{2, []string{"--all", "--include-exec"}},
	} {
		out, notes, code := recallCLI(t, append([]string{"heliotrope"}, tc.args...)...)
		if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != tc.n ||
			(tc.n == 1 && hits[0].SessionID != "z-interactive") || notes != "" {
			t.Errorf("search %v: code %d, %s\n%s", tc.args, code, out, notes)
		}
	}
	out, notes, code := recallCLI(t, "heliotrope assistant", "--all")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 0 {
		t.Errorf("search matched an artificial speaker label: code %d, %s\n%s", code, out, notes)
	}
	t.Setenv("OLLAMA_HOST", "ftp://localhost:11434")
	checkRun(nil)
	t.Setenv("OLLAMA_HOST", server.URL)
	// Switching models makes both files pending again and tests ordering in
	// the same opt-in pass.
	const model = "qwen3-embedding:fixture-v2"
	checkRun([][]string{{interactiveText}, {execText}}, "--embed-exec", "--model", model)
	if n, err := st.PendingChunksAll(model, true); err != nil || n != 0 {
		t.Fatalf("all pending chunks after opt-in = %d (%v)", n, err)
	}
	rows, err := st.Candidates(store.Filter{}, model)
	if err != nil || len(rows) != 2 {
		t.Fatalf("vectors after opt-in = %+v (%v)", rows, err)
	}
	stored := make(map[string]string)
	for _, r := range rows {
		stored[r.Mode] = r.Text
	}
	if want := (map[string]string{"interactive": interactiveText, "exec": execText}); !reflect.DeepEqual(stored, want) {
		t.Errorf("stored text = %q, want %q", stored, want)
	}
	if hits, err := st.Lexical("text : garden", store.Filter{}, 10); err != nil || len(hits) != 0 {
		t.Fatalf("embedding title leaked into the indexed text: %+v (%v)", hits, err)
	}
}

func TestIndexSyncsUnchangedExecTranscripts(t *testing.T) {
	for _, tc := range []string{"registry absent at migration", "legacy writer after migration"} {
		t.Run(tc, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())
			t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
			t.Setenv("CLAUDE_CODE_SESSION_ID", "")
			// The run succeeds with an invalid Ollama config only when no
			// chunks are queued for embedding.
			t.Setenv("OLLAMA_HOST", "ftp://localhost:11434")
			body := strings.Replace(claudeUser("headless", "Legacy cyclamen run"),
				`{"type":`, `{"entrypoint":"sdk","type":`, 1)
			path := claudeTranscript(t, "headless", body)
			info, err := os.Stat(path)
			if err != nil {
				t.Fatal(err)
			}
			st := fixtureStore(t)
			db := rawIndexDB(t)
			if tc == "legacy writer after migration" {
				if err := st.UpsertSession(store.SessionRow{
					Path: path, Source: "claude", SessionID: "headless", Mode: "exec",
					MtimeNs: info.ModTime().UnixNano(), Size: info.Size(),
				}); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := db.Exec(`INSERT INTO files(path, source, mtime_ns, size, indexed_at, embed_model, cursor)
				VALUES(?, 'claude', ?, ?, 1, '', ?)`, path, info.ModTime().UnixNano(), info.Size(), currentCursor); err != nil {
				t.Fatal(err)
			}
			if _, err := db.Exec(`INSERT INTO chunks(file_path, source, session_id, project, title, ts, role, text, embed_model)
				VALUES(?, 'claude', 'headless', '', 'Cyclamen', 1, 'user', 'Legacy cyclamen run', '')`, path); err != nil {
				t.Fatal(err)
			}
			if tc == "registry absent at migration" {
				for _, q := range []string{
					"DROP INDEX idx_files_mode_model",
					"DROP INDEX idx_interactive_files_model",
					"ALTER TABLE files DROP COLUMN mode",
					"DELETE FROM meta WHERE key='mode_backfilled_v1'",
				} {
					if _, err := db.Exec(q); err != nil {
						t.Fatal(err)
					}
				}
				fixtureStore(t) // Run Open's migration while sessions is empty.
			}
			var mode string
			if err := db.QueryRow("SELECT mode FROM files WHERE path=?", path).Scan(&mode); err != nil || mode != "interactive" {
				t.Fatalf("legacy file mode = %q (%v)", mode, err)
			}
			out, notes, code := recallCLI(t, "index")
			if run := readJSON[store.IndexRun](t, out); code != 0 || run.Status != "ok" ||
				run.Skipped != 1 || run.Changed != 0 || run.Chunks != 0 || run.PendingChunks != 0 {
				t.Fatalf("index did not sync the unchanged transcript: code %d, %s\n%s", code, out, notes)
			}
			if err := db.QueryRow("SELECT mode FROM files WHERE path=?", path).Scan(&mode); err != nil || mode != "exec" {
				t.Fatalf("synced file mode = %q (%v)", mode, err)
			}
			out, notes, code = recallCLI(t, "cyclamen", "--mode", "lexical")
			if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 0 || notes != "" {
				t.Fatalf("default search: code %d, %s\n%s", code, out, notes)
			}
			out, notes, code = recallCLI(t, "cyclamen", "--mode", "lexical", "--include-exec")
			if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 || hits[0].Path != path || notes != "" {
				t.Fatalf("opt-in keyword search: code %d, %s\n%s", code, out, notes)
			}
		})
	}
}

func TestExecEmbeddingHintForVectorSearch(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", embed.DefaultModel)
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	t.Setenv("OLLAMA_HOST", testOllama(t, func(_ string, texts []string) [][]float32 {
		return makeVectors(texts)
	}).URL)
	body := strings.Replace(claudeUser("headless", "Search for camellia"),
		`{"type":`, `{"entrypoint":"sdk","type":`, 1)
	path := claudeTranscript(t, "headless", body)
	if out, notes, code := recallCLI(t, "index"); code != 0 {
		t.Fatalf("index: code %d, %s\n%s", code, out, notes)
	}
	for _, tc := range []struct {
		flags []string
		hint  bool
	}{
		{[]string{"--mode", "semantic"}, false},
		{[]string{"--mode", "semantic", "--include-exec"}, true},
		{[]string{"--mode", "hybrid", "--include-exec"}, true},
		{[]string{"--mode", "lexical", "--include-exec"}, false},
	} {
		out, notes, code := recallCLI(t, append([]string{"camellia"}, tc.flags...)...)
		if code != 0 || strings.Contains(notes, "recall index --embed-exec") != tc.hint || !tc.hint && notes != "" {
			t.Errorf("search %v: code %d, %s\n%s", tc.flags, code, out, notes)
		}
	}

	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if out, notes, code := recallCLI(t, "camellia", "--mode", "semantic", "--include-exec"); code != 0 || notes != "" {
		t.Errorf("deleted exec transcript should not trigger a hint: code %d, %s\n%s", code, out, notes)
	}
}

func TestIndexRejectsInvalidModelWithoutChangingMetadata(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	st := fixtureStore(t)
	if err := st.SetMeta("embed_model", embed.DefaultModel); err != nil {
		t.Fatal(err)
	}
	claudeTranscript(t, "bad-model", claudeUser("bad-model", "An invalid model must fail before indexing."))
	const invalid = "qwen3-embedding:0.6b@abc"
	out, notes, code := recallCLI(t, "index", "--model", invalid)
	r := readJSON[store.IndexRun](t, out)
	if code != 1 || r.Status != "error" || r.TextCompletedAt != 0 ||
		!strings.Contains(notes, "invalid embedding model") || !strings.Contains(notes, invalid) {
		t.Fatalf("invalid model index: code %d, %s\n%s", code, out, notes)
	}
	if got, err := st.GetMeta("embed_model"); err != nil || got != embed.DefaultModel {
		t.Fatalf("embed_model = %q (%v); want %q", got, err, embed.DefaultModel)
	}
}

func TestFailedModelSwitchKeepsTheWorkingModel(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", "")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model string
			Input []string
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.Model == "missing" {
			http.Error(w, "model not found", http.StatusNotFound)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"embeddings": makeVectors(body.Input)})
	}))
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)
	claudeTranscript(t, "m1", claudeUser("m1", "Model switch test."))
	st := fixtureStore(t)
	index := func(wantCode int, wantModel string, args ...string) {
		t.Helper()
		out, notes, code := runRecall(t, append([]string{"index"}, args...)...)
		if got, err := st.GetMeta("embed_model"); err != nil || code != wantCode || got != wantModel {
			t.Fatalf("index %v: code %d, default model %q (%v)\n%s\n%s", args, code, got, err, out, notes)
		}
	}
	index(0, embed.DefaultModel)
	// The text pass rereads a rewritten transcript before the switch fails. Its
	// text is the same, so it must keep the vector it has.
	claudeTranscript(t, "m1", strings.Replace(claudeUser("m1", "Model switch test."), "17:00", "18:00", 1))
	index(1, embed.DefaultModel, "--model", "missing")
	out, notes, code := runRecall(t, "switch", "--mode", "semantic")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 {
		t.Fatalf("semantic search after a failed switch: code %d, %s\n%s", code, out, notes)
	}
	index(0, embed.DefaultModel)
	index(0, "bge-m3", "--model", "bge-m3")
	// With nothing left to embed, a switch waits for the next vectors.
	claudeTranscript(t, "m1", "")
	index(0, "bge-m3", "--model", "nomic-embed-text")
	claudeTranscript(t, "m1", claudeUser("m1", "Something to embed."))
	index(0, "nomic-embed-text")
}

func TestOnlyAModelWithVectorsBecomesCurrent(t *testing.T) {
	// The server knows every model except "missing", returns dims dimensions, and
	// fails for texts that contain refuse.
	var refuse atomic.Value
	refuse.Store("")
	var dims atomic.Int32
	dims.Store(2)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model string
			Input []string
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.Model == "missing" {
			http.Error(w, "model not found", http.StatusNotFound)
			return
		}
		if bad := refuse.Load().(string); bad != "" && strings.Contains(strings.Join(body.Input, "\n"), bad) {
			http.Error(w, "out of memory", http.StatusInternalServerError)
			return
		}
		vectors := make([][]float32, len(body.Input))
		for i := range vectors {
			vectors[i] = make([]float32, dims.Load())
			vectors[i][0] = 1
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"embeddings": vectors})
	}))
	defer server.Close()
	setup := func(t *testing.T) *store.Store {
		t.Setenv("HOME", t.TempDir())
		t.Setenv("RECALL_EMBED_MODEL", "")
		t.Setenv("OLLAMA_HOST", server.URL)
		dims.Store(2)
		return fixtureStore(t)
	}
	index := func(t *testing.T, st *store.Store, wantCode int, wantRun, wantCurrent string, args ...string) store.IndexRun {
		t.Helper()
		out, notes, code := runRecall(t, append([]string{"index"}, args...)...)
		run := readJSON[store.IndexRun](t, out)
		current, err := st.CurrentModel()
		if err != nil || code != wantCode || run.Model != wantRun || current != wantCurrent {
			t.Fatalf("index %v: code %d, ran %q, current %q (%v); want %d, %q, %q\n%s", args, code, run.Model, current, err, wantCode, wantRun, wantCurrent, notes)
		}
		return run
	}
	find := func(t *testing.T, want int, args ...string) string {
		t.Helper()
		out, notes, code := runRecall(t, append([]string{"heliotrope", "--include-exec"}, args...)...)
		if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != want {
			t.Errorf("search %v: code %d, %d hits, want %d\n%s", args, code, len(hits), want, notes)
		}
		return notes
	}
	const original, other = embed.DefaultModel, "bge-m3"

	t.Run("nothing to embed", func(t *testing.T) {
		st := setup(t)
		claudeTranscript(t, "job", strings.Replace(claudeUser("job", "Nightly heliotrope report."), `{"type":`, `{"entrypoint":"sdk","type":`, 1))
		index(t, st, 0, original, original, "--embed-exec")
		index(t, st, 0, "missing", original, "--model", "missing")
		find(t, 1, "--mode", "semantic")
		// The model is tried once there is something to embed, and only once.
		claudeTranscript(t, "chat", claudeUser("chat", "A heliotrope question."))
		index(t, st, 1, "missing", original)
		index(t, st, 0, original, original)
		find(t, 2, "--mode", "semantic")
	})
	t.Run("first index", func(t *testing.T) {
		st := setup(t)
		claudeTranscript(t, "chat", claudeUser("chat", "A heliotrope question."))
		index(t, st, 1, "missing", "", "--model", "missing")
		if notes := find(t, 1); !strings.Contains(notes, "1 chunk not yet embedded") {
			t.Errorf("search before any vector: %s", notes)
		}
		index(t, st, 0, original, original)
	})
	t.Run("Ollama offline", func(t *testing.T) {
		st := setup(t)
		claudeTranscript(t, "chat", claudeUser("chat", "A heliotrope question."))
		index(t, st, 0, original, original)
		for _, again := range [][]string{nil, {"--model", original}} {
			t.Setenv("OLLAMA_HOST", closedOllama(t))
			if run := index(t, st, 0, other, original, "--model", other); run.PendingChunks != 1 || run.EmbedError == "" {
				t.Fatalf("offline switch = %+v", run)
			}
			t.Setenv("OLLAMA_HOST", server.URL)
			find(t, 1, "--mode", "semantic")
			if again != nil { // asking for the current model takes the request back, offline too
				t.Setenv("OLLAMA_HOST", closedOllama(t))
				claudeTranscript(t, "later", claudeUser("later", "Another question."))
				index(t, st, 0, original, original, again...)
				t.Setenv("OLLAMA_HOST", server.URL)
				index(t, st, 0, original, original)
				continue
			}
			index(t, st, 0, other, other) // a plain run finishes the switch
			find(t, 1, "--mode", "semantic")
			index(t, st, 0, original, original, "--model", original)
		}
	})
	t.Run("vector size changes", func(t *testing.T) {
		st := setup(t)
		claudeTranscript(t, "chat", claudeUser("chat", "A heliotrope question."))
		claudeTranscript(t, "other", claudeUser("other", "Something else."))
		index(t, st, 0, original, original)
		dims.Store(3)
		if notes := find(t, 0, "--mode", "semantic"); !strings.Contains(notes, "vectors of another size (run: recall index)") {
			t.Errorf("no hint about the changed size: %s", notes)
		}
		find(t, 1) // hybrid: only the keyword match
		// The vectors stay until the model confirms the change.
		t.Setenv("OLLAMA_HOST", closedOllama(t))
		if run := index(t, st, 0, original, original); run.EmbedError == "" {
			t.Errorf("offline run hid that it could not check the vectors: %+v", run)
		}
		t.Setenv("OLLAMA_HOST", server.URL)
		dims.Store(2)
		find(t, 2, "--mode", "semantic")
		dims.Store(3)
		if run := index(t, st, 0, original, original); run.Chunks != 2 || run.PendingChunks != 0 || run.Remodeled != 2 {
			t.Errorf("reindex after the change = %+v", run)
		}
		if notes := find(t, 2, "--mode", "semantic"); notes != "" {
			t.Errorf("the hint stayed: %s", notes)
		}
		// Without a search in between, new text reveals the change.
		dims.Store(4)
		claudeTranscript(t, "new", claudeUser("new", "Another heliotrope question."))
		if run := index(t, st, 0, original, original); run.Chunks != 3 || run.PendingChunks != 0 || run.New != 1 || run.Remodeled != 2 {
			t.Errorf("index after the second change = %+v", run)
		}
		find(t, 3, "--mode", "semantic")
	})

	nightly := func(t *testing.T, id string) {
		claudeTranscript(t, id, strings.Replace(claudeUser(id, "Nightly heliotrope report "+id+"."), `{"type":`, `{"entrypoint":"sdk","type":`, 1))
	}
	t.Run("recorded without vectors by an older version", func(t *testing.T) {
		st := setup(t)
		claudeTranscript(t, "chat", claudeUser("chat", "A heliotrope question."))
		index(t, st, 0, other, other, "--model", other)
		db := rawIndexDB(t)
		agyExec(t, db, `DELETE FROM meta WHERE key='embed_model_proven'`)
		agyExec(t, db, `UPDATE meta SET value='missing' WHERE key='embed_model'`)
		find(t, 1, "--mode", "semantic")
		index(t, st, 0, other, other)
		if recorded, err := st.GetMeta("embed_model"); err != nil || recorded != other {
			t.Errorf("recorded model = %q (%v), want %q", recorded, err, other)
		}
	})
	t.Run("recorded without any vectors by an older version", func(t *testing.T) {
		st := setup(t)
		claudeTranscript(t, "chat", claudeUser("chat", "A heliotrope question."))
		t.Setenv("OLLAMA_HOST", closedOllama(t))
		index(t, st, 0, original, "")
		legacy := func(model string) {
			if err := errors.Join(st.CancelModelRequest(), st.SetMeta("embed_model", model)); err != nil {
				t.Fatal(err)
			}
		}
		// It may be a first index that Ollama was offline for, so it is tried.
		legacy(other)
		if notes := find(t, 1); !strings.Contains(notes, "1 chunk not yet embedded") {
			t.Errorf("search before any vector: %s", notes)
		}
		index(t, st, 0, other, "")
		legacy("missing")
		t.Setenv("OLLAMA_HOST", server.URL)
		index(t, st, 1, "missing", "")
		find(t, 0, "--mode", "semantic") // embeds with the default model
		index(t, st, 0, original, original)
		find(t, 1, "--mode", "semantic")
	})
	t.Run("current model loses its vectors", func(t *testing.T) {
		st := setup(t)
		nightly(t, "job")
		index(t, st, 0, original, original, "--embed-exec")
		chat := claudeTranscript(t, "chat", claudeUser("chat", "A heliotrope question."))
		index(t, st, 0, other, other, "--model", other) // the exec session stays on the original
		if err := os.Remove(chat); err != nil {
			t.Fatal(err)
		}
		index(t, st, 0, other, other)
	})
	t.Run("exec sessions of an unfinished switch", func(t *testing.T) {
		st := setup(t)
		claudeTranscript(t, "chat", claudeUser("chat", "A heliotrope question."))
		nightly(t, "job")
		index(t, st, 0, original, original, "--embed-exec")
		t.Setenv("OLLAMA_HOST", closedOllama(t))
		index(t, st, 0, other, original, "--model", other, "--embed-exec")
		if run := index(t, st, 0, other, original); run.PendingChunks != 2 {
			t.Errorf("offline retry = %+v, want 2 pending chunks", run)
		}
		if path, err := store.DefaultPath(); err != nil {
			t.Error(err)
		} else {
			locked := store.IndexRun{Status: "locked"}
			if store.RecordLockedRun(path, &locked, true, false); locked.Model != other || locked.PendingChunks != 2 {
				t.Errorf("run that met a lock = %+v, want 2 chunks pending for %s", locked, other)
			}
		}
		// The interactive session is embedded first, which completes the switch
		// but not the request.
		t.Setenv("OLLAMA_HOST", server.URL)
		refuse.Store("Nightly")
		index(t, st, 1, other, other)
		refuse.Store("")
		if run := index(t, st, 0, other, other); run.Chunks != 1 || run.PendingChunks != 0 {
			t.Errorf("plain retry = %+v, want the exec chunk", run)
		}
		find(t, 2, "--mode", "semantic")

		// Once that is done, exec sessions are opt-in again.
		nightly(t, "second")
		if run := index(t, st, 0, other, other); run.Chunks != 0 {
			t.Errorf("a plain run embedded a new exec session: %+v", run)
		}
		// A failed switch takes its request along, and one for the current model
		// can be withdrawn.
		index(t, st, 1, "missing", other, "--model", "missing", "--embed-exec")
		if requested, err := st.ExecRequested("missing"); err != nil || requested {
			t.Errorf("the failed switch left its request behind (%v)", err)
		}
		if run := index(t, st, 0, other, other); run.Chunks != 0 {
			t.Errorf("the run after a failed switch = %+v", run)
		}
		refuse.Store("Nightly")
		index(t, st, 1, other, other, "--embed-exec")
		index(t, st, 1, other, other)
		index(t, st, 0, other, other, "--embed-exec=false")
		index(t, st, 0, other, other)
		refuse.Store("")
	})
	t.Run("vector size changes for exec sessions", func(t *testing.T) {
		st := setup(t)
		claudeTranscript(t, "chat", claudeUser("chat", "A heliotrope question."))
		nightly(t, "job")
		index(t, st, 0, original, original, "--embed-exec")
		dims.Store(3)
		const hint = "(run: recall index --embed-exec)"
		if notes := find(t, 0, "--mode", "semantic"); !strings.Contains(notes, "2 chunks matched by keyword only") || !strings.Contains(notes, hint) {
			t.Errorf("no hint about exec sessions: %s", notes)
		}
		// A plain run replaces only what it embeds.
		if run := index(t, st, 0, original, original); run.Chunks != 1 || run.PendingChunks != 0 {
			t.Errorf("plain run = %+v, want 1 chunk", run)
		}
		var vectors int
		if err := rawIndexDB(t).QueryRow(`SELECT COUNT(*) FROM chunks WHERE length(embedding)>0`).Scan(&vectors); err != nil || vectors != 2 {
			t.Errorf("%d vectors left (%v), want 2", vectors, err)
		}
		// No search has to notice again before the run that can fix the rest.
		if run := index(t, st, 0, original, original, "--embed-exec"); run.Chunks != 1 || run.PendingChunks != 0 {
			t.Errorf("run with exec sessions = %+v, want 1 chunk", run)
		}
		if notes := find(t, 2, "--mode", "semantic"); notes != "" {
			t.Errorf("the hint stayed: %s", notes)
		}
	})
}

func TestSwitchingBackKeepsVectorsOfRewrittenExecSessions(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("RECALL_EMBED_MODEL", "")
	t.Setenv("OLLAMA_HOST", testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) }).URL)
	content := strings.Replace(claudeUser("job", "Nightly heliotrope report."), `{"type":`, `{"entrypoint":"sdk","type":`, 1)
	claudeTranscript(t, "job", content)
	index := func(args ...string) {
		t.Helper()
		if out, notes, code := runRecall(t, append([]string{"index"}, args...)...); code != 0 {
			t.Fatalf("index %v: code %d, %s\n%s", args, code, out, notes)
		}
	}
	index("--embed-exec")
	index("--model", "bge-m3") // leaves the exec session on the first model
	claudeTranscript(t, "job", strings.Replace(content, "17:00", "18:00", 1))
	index("--model", embed.DefaultModel)
	out, notes, code := runRecall(t, "heliotrope", "--mode", "semantic", "--include-exec")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 {
		t.Fatalf("semantic search after switching back: code %d, %s\n%s", code, out, notes)
	}
}

func TestCompressionAfterInterruptedSwitchKeepsBothModels(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("RECALL_EMBED_MODEL", "")
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)

	// The heliotrope prompt opens the first embedding batch and is repeated in
	// the second, so an interruption between them leaves its copies on two models.
	const prompt = "Nightly heliotrope report."
	var rollout strings.Builder
	rollout.WriteString(`{"timestamp":"2026-12-17T00:00:00Z","type":"session_meta","payload":{"id":"job-id","cwd":"/w","source":"exec","timestamp":"2026-12-17T00:00:00Z"}}` + "\n")
	for i := range 65 {
		text := prompt
		if i%64 != 0 {
			text = fmt.Sprintf("Progress marker %d.", i)
		}
		fmt.Fprintf(&rollout, `{"timestamp":"2026-12-17T00:01:00Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":%q}]}}`+"\n", text)
	}
	dir := filepath.Join(home, ".codex", "sessions", "2026", "12", "17")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	plain := filepath.Join(dir, "rollout-2026-12-17T00-00-00-job-id.jsonl")
	if err := os.WriteFile(plain, []byte(rollout.String()), 0o600); err != nil {
		t.Fatal(err)
	}
	if out, notes, code := runRecall(t, "index", "--embed-exec"); code != 0 {
		t.Fatalf("first index: code %d, %s\n%s", code, out, notes)
	}

	secondBatch, release := make(chan struct{}), make(chan struct{})
	blocking := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Input []string }
		_ = json.NewDecoder(r.Body).Decode(&body)
		if len(body.Input) == 1 {
			close(secondBatch)
			<-release
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"embeddings": makeVectors(body.Input)})
	}))
	defer blocking.Close()
	defer close(release)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	cmd := recallCommand(ctx, "index", "--embed-exec", "--model", "bge-m3")
	cmd.Env = append(cmd.Environ(), "OLLAMA_HOST="+blocking.URL)
	var notes bytes.Buffer
	cmd.Stderr = &notes
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case <-secondBatch:
	case err := <-done:
		t.Fatalf("switch exited before its second batch: %v\n%s", err, notes.String())
	}
	if err := cmd.Process.Signal(os.Interrupt); err != nil {
		t.Fatal(err)
	}
	if err := <-done; cmd.ProcessState.ExitCode() != 130 {
		t.Fatalf("interrupted switch: %v\n%s", err, notes.String())
	}

	encoder, err := zstd.NewWriter(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer encoder.Close()
	if err := os.WriteFile(plain+".zst", encoder.EncodeAll([]byte(rollout.String()), nil), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(plain); err != nil {
		t.Fatal(err)
	}
	// Without --embed-exec nothing is embedded again, so only kept vectors count.
	if out, notes, code := runRecall(t, "index", "--model", embed.DefaultModel); code != 0 {
		t.Fatalf("switching back: code %d, %s\n%s", code, out, notes)
	}
	for _, model := range []string{embed.DefaultModel, "bge-m3"} {
		out, notes, code := runRecall(t, prompt, "--mode", "semantic", "--include-exec", "--model", model)
		if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 {
			t.Errorf("semantic search on %s: code %d, %s\n%s", model, code, out, notes)
		}
	}
}
