package main

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ramsrib/recall-cli/internal/index"
	"github.com/ramsrib/recall-cli/internal/search"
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
	// A key can be the user name, with no password to redact.
	const user = "sk-dummy"
	t.Setenv("OLLAMA_HOST", "http://"+user+"@"+closed)
	out, notes, code = runRecall(t, "index")
	if run := readJSON[store.IndexRun](t, out); code != 0 || run.Host != "http://"+closed || !strings.Contains(run.EmbedError, "ollama unreachable") {
		t.Fatalf("index: code %d, %s\n%s", code, out, notes)
	}
	history, _, _ = runRecall(t, "index", "--history")
	if _, searchNotes, _ := runRecall(t, "walrus"); strings.Contains(out+notes+history+searchNotes, user) {
		t.Errorf("OLLAMA_HOST user name printed:\n%s\n%s\n%s\n%s", out, notes, history, searchNotes)
	}

	// The environment default still applies, and an explicit empty flag disables it.
	if _, notes, _ := runRecall(t, "walrus", "--mode", "lexical"); !strings.Contains(notes, "reranking failed") {
		t.Errorf("RECALL_RERANK_HOST was ignored: %s", notes)
	}
	if _, notes, _ := runRecall(t, "walrus", "--mode", "lexical", "--rerank-host="); strings.Contains(notes, "reranking failed") {
		t.Errorf("--rerank-host= did not disable reranking: %s", notes)
	}
}

func TestCredentialsSavedByOlderVersionsAreRemoved(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	const user, password = "sk-dummy", "hunter2"
	st := fixtureStore(t)
	for i, r := range []store.IndexRun{
		{Host: "http://" + user + ":" + password + "@localhost:bad",
			EmbedError: `invalid OLLAMA_HOST "http://` + user + ":" + password + `@localhost:bad": parse "http://` + user + ":" + password + `@localhost:bad": invalid port ":bad" after host`},
		{Host: user + ":" + password + "/x@localhost", Error: `invalid OLLAMA_HOST "` + user + ":" + password + `/x@localhost": invalid port ":` + password + `" after host`},
		{Host: "http://" + user + ":12?" + password + "@localhost", EmbedError: `invalid OLLAMA_HOST "http://` + user + ":12?" + password + `@localhost": query strings and fragments are unsupported`},
		{Host: "http://" + user + ":xxxxx@localhost:11434",
			EmbedError: `ollama unreachable at http://` + user + `:xxxxx@localhost:11434 (is it running?): Post "http://` + user + `:***@localhost:11434/api/embed": refused`},
		{Host: "http://" + user + ":x@localhost:11434", Error: "embed /tmp/a.jsonl: ollama /api/embed 403 Forbidden: hunt\\u0065r2\nhunt%65r2",
			EmbedError: `ollama request failed: malformed HTTP response "hunt\x65r2"`},
		{Host: "http://localhost:11434", EmbedError: "ollama /api/embed 500 Internal Server Error: hunt\\u0065r2"}, // cleaned host, not the message
		{Host: "http://localhost:11434", EmbedError: "embed dimension mismatch for m@512: got 2 want 512"},
	} {
		r.StartedAt, r.Status = int64(i+1), "error"
		if err := st.LogIndexRun(&r); err != nil {
			t.Fatal(err)
		}
	}
	// Older versions don't have the column, so their runs get its default.
	_, _ = rawIndexDB(t).Exec(`UPDATE index_runs SET credential_free=0`)
	check := func() {
		t.Helper()
		for _, args := range [][]string{{"index", "--history"}, {"index", "--history", "--pretty"}} {
			out, _, _ := runRecall(t, args...)
			if strings.Contains(out, user) || strings.Contains(out, password) || strings.Contains(out, "hunt") {
				t.Errorf("%v printed saved credentials:\n%s", args, out)
			}
			if !strings.Contains(out, "http://localhost:11434") || !strings.Contains(out, "refused") || !strings.Contains(out, "ollama request failed") || !strings.Contains(out, "mismatch for m@512: got 2") {
				t.Errorf("%v lost the rest of the history:\n%s", args, out)
			}
		}
	}
	check()
	if _, notes, code := runRecall(t, "index"); code != 0 {
		t.Fatalf("index: code %d\n%s", code, notes)
	}
	check()
	var left int
	if err := rawIndexDB(t).QueryRow(`SELECT COUNT(*) FROM index_runs WHERE host||COALESCE(error,'')||embed_error LIKE '%'||?||'%'
		OR host||COALESCE(error,'')||embed_error LIKE '%'||?||'%'`, user, password).Scan(&left); err != nil || left != 0 {
		t.Fatalf("%d runs still hold credentials (%v)", left, err)
	}
}

// A server can repeat the configured credentials in any encoding, so nothing it
// writes may be shown. Every answer here contains "quagmire".
func TestNothingFromServersWithCredentialsIsPrinted(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	claudeTranscript(t, "one", claudeUser("one", "walrus"))
	raw := func(format string, args ...any) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			conn, _, _ := w.(http.Hijacker).Hijack()
			fmt.Fprintf(conn, format, args...)
			conn.Close()
		}
	}
	redirect := func(to string) http.HandlerFunc {
		return raw("HTTP/1.1 307 quagmire\r\nLocation: %s\r\nContent-Length: 0\r\n\r\n", to)
	}
	answers := map[string]http.HandlerFunc{
		"malformed redirect":         redirect("http://bad host/%zz?quagmire"),
		"redirect to another server": redirect("http://quagmire.invalid/"),
		"escaped error": func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, `{"error":"quagmire: open\u0026sesame"}`, http.StatusForbidden)
		},
		"malformed response": raw("quagmire\r\n\r\n"),
		"malformed header":   raw("HTTP/1.1 200 OK\r\nquagmire\r\n\r\n"),
		"status line":        raw("HTTP/1.1 500 quagmire\r\nContent-Length: 0\r\n\r\n"),
		"wrong type":         raw("HTTP/1.1 200 OK\r\n\r\n%s", `{"embeddings":[[8675309e99]],"results":[{"index":8675309e99}],"note":"quagmire"}`),
	}
	for name, answer := range answers {
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(answer)
			defer server.Close()
			withUser := strings.Replace(server.URL, "://", "://someone:open%26sesame@", 1)
			check := func(what, text string) {
				t.Helper()
				for _, secret := range []string{"quagmire", "sesame", "8675309"} {
					if strings.Contains(text, secret) {
						t.Errorf("%s shows %q:\n%s", what, secret, text)
					}
				}
			}
			t.Setenv("OLLAMA_HOST", withUser)
			out, notes, code := runRecall(t, "index")
			if run := readJSON[store.IndexRun](t, out); code != 1 || run.EmbedError == "" {
				t.Errorf("index: code %d, %s\n%s", code, out, notes)
			}
			check("index", out+notes)
			out, _, _ = runRecall(t, "index", "--history")
			check("history", out)
			for _, host := range []string{withUser, server.URL + "?api_key=hunter2"} {
				out, notes, code = runRecall(t, "walrus", "--mode", "lexical", "--rerank-host", host)
				if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 || !strings.Contains(notes, "reranking failed") {
					t.Errorf("search: code %d, %s\n%s", code, out, notes)
				}
				check("search", notes)
			}
		})
	}
}

// A redirect on the same server can put credentials in an address that had none.
func TestNothingIsPrintedFromServersAfterARedirect(t *testing.T) {
	answers := map[string]http.HandlerFunc{
		"error text": func(w http.ResponseWriter, r *http.Request) { http.Error(w, "denied: "+r.URL.String(), 403) },
		"wrong type": func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprint(w, `{"embeddings":[[8675309e99]],"results":[{"index":8675309e99}]}`)
		},
		"second redirect": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Location", "http://8675309.invalid/")
			w.WriteHeader(307)
		},
		"invalid response": func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			conn, _, _ := w.(http.Hijacker).Hijack()
			fmt.Fprint(conn, "8675309\r\n\r\n")
			conn.Close()
		},
	}
	for name, answer := range answers {
		for _, to := range []string{"/moved?access_token=8675309", "/moved/8675309"} {
			t.Run(name+to[6:7], func(t *testing.T) {
				t.Setenv("HOME", t.TempDir())
				claudeTranscript(t, "one", claudeUser("one", "walrus"))
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if strings.HasPrefix(r.URL.Path, "/moved") {
						answer(w, r)
						return
					}
					http.Redirect(w, r, to, http.StatusTemporaryRedirect)
				}))
				defer server.Close()
				t.Setenv("OLLAMA_HOST", server.URL)
				out, notes, code := runRecall(t, "index")
				if run := readJSON[store.IndexRun](t, out); code != 1 || run.EmbedError == "" {
					t.Errorf("index: code %d, %s\n%s", code, out, notes)
				}
				history, _, _ := runRecall(t, "index", "--history")
				_, reranked, code := runRecall(t, "walrus", "--mode", "lexical", "--rerank-host", server.URL)
				if code != 0 || !strings.Contains(reranked, "reranking failed") {
					t.Errorf("search: code %d\n%s", code, reranked)
				}
				for _, text := range []string{out, notes, history, reranked} {
					if strings.Contains(text, "8675309") {
						t.Errorf("the token is shown:\n%s", text)
					}
				}
			})
		}
	}
}

func TestRedirectsStayOnTheConfiguredServer(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	claudeTranscript(t, "one", claudeUser("one", "walrus"))
	var leaked atomic.Int32
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		leaked.Add(1)
		_, _ = w.Write([]byte(`{"embeddings":[[1,0]],"results":[{"index":0,"score":1}]}`))
	}))
	defer other.Close()
	target := other.URL
	first := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/moved" {
			_, _ = w.Write([]byte(`{"embeddings":[[1,0]],"results":[{"index":0,"score":1}]}`))
			return
		}
		http.Redirect(w, r, target+"/moved", http.StatusTemporaryRedirect)
	}))
	defer first.Close()
	t.Setenv("OLLAMA_HOST", first.URL)

	out, notes, code := runRecall(t, "index")
	if run := readJSON[store.IndexRun](t, out); code != 1 || run.Chunks != 0 || !strings.Contains(run.EmbedError, "refused a redirect to another server, "+other.URL) {
		t.Errorf("index through a redirect: code %d, %s\n%s", code, out, notes)
	}
	rerank := []string{"walrus", "--mode", "lexical", "--rerank-host", first.URL + "?api_key=hunter2"}
	if _, notes, code := runRecall(t, rerank...); code != 0 || !strings.Contains(notes, "reranking failed") || strings.Contains(notes, "hunter2") {
		t.Errorf("reranking through a redirect: code %d\n%s", code, notes)
	}
	if n := leaked.Load(); n != 0 {
		t.Errorf("the other server got %d requests", n)
	}

	target = "" // a redirect on the same server is fine
	if out, notes, code := runRecall(t, "index"); code != 0 || readJSON[store.IndexRun](t, out).Chunks != 1 {
		t.Errorf("index through a redirect on one server: code %d, %s\n%s", code, out, notes)
	}
	if _, notes, code := runRecall(t, rerank...); code != 0 || strings.Contains(notes, "reranking failed") {
		t.Errorf("reranking through a redirect on one server: code %d\n%s", code, notes)
	}
}
