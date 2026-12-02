package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/search"
	"github.com/ramsrib/recall-cli/internal/store"
)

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
	a, b, c := "long-lived marigold", "other transcript lavender", "entirely new primrose"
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
	if r := run(); r.Appended != 1 || r.Chunks != 1 || r.PendingChunks != 0 {
		t.Fatalf("append run = %+v", r)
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
		runs[1].Status != "running" || runs[1].TextCompletedAt != completed || runs[1].PendingChunks != 65 {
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
	if !hardKill && (previous.Skipped != 0 || previous.Remodeled != 1 || len(previous.Files) != 1 || previous.Files[0].How != "remodeled") {
		t.Fatalf("history lost the partial file classification: %+v", previous)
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

func testOllama(t *testing.T, respond func(string, []string) [][]float32) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model string
			Input []string
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"embeddings": respond(body.Model, body.Input)})
	}))
	t.Cleanup(server.Close)
	return server
}

func makeVectors(texts []string) [][]float32 {
	vectors := make([][]float32, len(texts))
	for i := range vectors {
		vectors[i] = []float32{1, 0}
	}
	return vectors
}
