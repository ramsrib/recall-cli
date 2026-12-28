package main

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ramsrib/recall-cli/internal/index"
	"github.com/ramsrib/recall-cli/internal/store"
)

func TestRecallCLIHelper(t *testing.T) {
	if os.Getenv("RECALL_TEST_HELPER") != "1" {
		return
	}
	os.Exit(defaultCLI().run(os.Args[3:]))
}

func recallCommand(ctx context.Context, args ...string) *exec.Cmd {
	args = append([]string{"-test.run=^TestRecallCLIHelper$", "--"}, args...)
	cmd := exec.CommandContext(ctx, os.Args[0], args...)
	cmd.Env = append(os.Environ(), "RECALL_TEST_HELPER=1")
	return cmd
}

// recallCLI invokes the compiled test binary as a subprocess — use when
// testing OS-level behavior (flock, signals, exit codes, child processes).
func recallCLI(t *testing.T, args ...string) (stdout, stderr string, status int) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	cmd := recallCommand(ctx, args...)
	var out, notes bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &notes
	if err := cmd.Run(); err != nil {
		var exit *exec.ExitError
		if ctx.Err() != nil || !errors.As(err, &exit) {
			t.Fatalf("recall %v: %v\n%s", args, err, notes.String())
		}
		status = exit.ExitCode()
	}
	return out.String(), notes.String(), status
}

// runRecall invokes the CLI in-process with captured stdout/stderr — fast and
// race-detector-friendly for CLI dispatch, flag validation, and JSON contracts.
func runRecall(t *testing.T, args ...string) (stdout, stderr string, status int) {
	t.Helper()
	var out, notes bytes.Buffer
	c := &cli{stdout: &out, stderr: &notes}
	code := c.run(args)
	return out.String(), notes.String(), code
}

func readJSON[T any](t *testing.T, output string) T {
	t.Helper()
	var result T
	if err := json.Unmarshal([]byte(output), &result); err != nil {
		t.Fatalf("invalid JSON %q: %v", output, err)
	}
	return result
}

func fixtureStore(t *testing.T) *store.Store {
	t.Helper()
	path, err := store.DefaultPath()
	if err != nil {
		t.Fatal(err)
	}
	st, err := store.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	return st
}

func rawIndexDB(t *testing.T) *sql.DB {
	t.Helper()
	path, err := store.DefaultPath()
	if err != nil {
		t.Fatal(err)
	}
	db, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	return db
}

func claudeTranscript(t *testing.T, id, content string) string {
	t.Helper()
	dir := filepath.Join(os.Getenv("HOME"), ".claude", "projects", "fixture")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, id+".jsonl")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func claudeUser(id, text string) string {
	body, _ := json.Marshal(text)
	return fmt.Sprintf(`{"type":"user","sessionId":%q,"cwd":"/tmp/fixture","timestamp":"2026-12-02T17:00:00Z","message":{"role":"user","content":%s}}`,
		id, body) + "\n"
}

func closedOllama(t *testing.T) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	url := "http://" + listener.Addr().String()
	listener.Close()
	return url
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

type silentIndexProgress struct{}

func (silentIndexProgress) Planned(int, int)             {}
func (silentIndexProgress) Embedding(int)                {}
func (silentIndexProgress) Started(int, string, string)  {}
func (silentIndexProgress) Embedded(int, int)            {}
func (silentIndexProgress) Finished(int, index.FileStat) {}
func (silentIndexProgress) Note(string)                  {}

func TestCredentialsInHostsAreNotPrinted(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	claudeTranscript(t, "one", claudeUser("one", "walrus"))
	const secret = "hunter2"

	t.Setenv("OLLAMA_HOST", "http://user:"+secret+"@localhost:bad")
	out, notes, code := runRecall(t, "index")
	history, _, _ := runRecall(t, "index", "--history")
	if run := readJSON[store.IndexRun](t, out); code != 1 || !strings.Contains(run.EmbedError, "invalid OLLAMA_HOST") {
		t.Fatalf("index: code %d, %s\n%s", code, out, notes)
	}
	if strings.Contains(out+notes+history, secret) {
		t.Errorf("OLLAMA_HOST password printed:\n%s\n%s\n%s", out, notes, history)
	}

	closed := strings.TrimPrefix(closedOllama(t), "http://")
	for _, host := range []string{
		"http://user:" + secret + "@" + closed, "http://" + closed + "?api_key=" + secret, "http://user:" + secret + "@localhost:bad",
	} {
		t.Setenv("RECALL_RERANK_HOST", host)
		for _, args := range [][]string{{"memory", "--help"}, {"walrus", "--nope"}, {"walrus", "--mode", "lexical"}} {
			out, notes, _ := runRecall(t, args...)
			if strings.Contains(out+notes, secret) {
				t.Errorf("%v printed the reranker credentials:\n%s%s", args, out, notes)
			}
		}
	}
	// The environment default still applies, and an explicit empty flag disables it.
	if _, notes, _ := runRecall(t, "walrus", "--mode", "lexical"); !strings.Contains(notes, "reranking failed") {
		t.Errorf("RECALL_RERANK_HOST was ignored: %s", notes)
	}
	if _, notes, _ := runRecall(t, "walrus", "--mode", "lexical", "--rerank-host="); strings.Contains(notes, "reranking failed") {
		t.Errorf("--rerank-host= did not disable reranking: %s", notes)
	}
}
