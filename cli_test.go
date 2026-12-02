package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/ramsrib/recall-cli/internal/store"
)

func TestRecallCLIHelper(t *testing.T) {
	if os.Getenv("RECALL_TEST_HELPER") != "1" {
		return
	}
	os.Args = append([]string{"recall"}, os.Args[3:]...)
	main()
	os.Exit(0)
}

func recallCommand(ctx context.Context, args ...string) *exec.Cmd {
	args = append([]string{"-test.run=^TestRecallCLIHelper$", "--"}, args...)
	cmd := exec.CommandContext(ctx, os.Args[0], args...)
	cmd.Env = append(os.Environ(), "RECALL_TEST_HELPER=1")
	return cmd
}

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
