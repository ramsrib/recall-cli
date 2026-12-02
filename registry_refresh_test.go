package main

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/index"
	"github.com/ramsrib/recall-cli/internal/store"
)

type discoveryCallback struct {
	silentIndexProgress
	afterDiscovery func()
}

func (p discoveryCallback) Planned(int, int) { p.afterDiscovery() }

func TestIndexDoesNotPruneSessionConcurrentlyListedAfterDiscovery(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	st := fixtureStore(t)
	progress := discoveryCallback{afterDiscovery: func() {
		claudeTranscript(t, "late", claudeUser("late", "Created while the index is paused."))
		out, notes, code := recallCLI(t, "list")
		if rows := readJSON[[]store.SessionMeta](t, out); code != 0 || len(rows) != 1 || rows[0].SessionID != "late" {
			t.Fatalf("list should register the newly created file: %d, %s\n%s", code, out, notes)
		}
	}}
	if _, err := index.Run(context.Background(), st, embed.New(embed.DefaultModel), time.Now().Unix(), progress, nil); err != nil {
		t.Fatal(err)
	}
	if _, _, _, ok, err := st.SessionByID("late"); err != nil || !ok {
		t.Fatalf("index pruned a session registered after discovery: found %t (%v)", ok, err)
	}
}

func TestIndexRechecksRegistryPathsBeforePruning(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OLLAMA_HOST", closedOllama(t))
	st := fixtureStore(t)
	for _, id := range []string{"restored", "gone"} {
		path := claudeTranscript(t, id, claudeUser(id, "Original transcript."))
		if err := st.UpsertSession(store.SessionRow{Path: path, Source: "claude", SessionID: id}); err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(path); err != nil {
			t.Fatal(err)
		}
	}
	progress := discoveryCallback{afterDiscovery: func() {
		claudeTranscript(t, "restored", claudeUser("restored", "Restored after discovery."))
	}}
	if _, err := index.Run(context.Background(), st, embed.New(embed.DefaultModel), time.Now().Unix(), progress, nil); err != nil {
		t.Fatal(err)
	}
	for id, want := range map[string]bool{"restored": true, "gone": false} {
		if _, _, _, ok, err := st.SessionByID(id); err != nil || ok != want {
			t.Errorf("registry kept %s = %t (%v), want %t", id, ok, err, want)
		}
	}
}

func TestListPrunesExcludedSidecarEvenWhileItExists(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	st := fixtureStore(t)
	path := claudeTranscript(t, "side-channel.mentes", claudeUser("legacy-sidecar", "Old sidecar."))
	if err := st.UpsertSession(store.SessionRow{Path: path, Source: "claude", SessionID: "legacy-sidecar"}); err != nil {
		t.Fatal(err)
	}
	out, notes, code := recallCLI(t, "list")
	if rows := readJSON[[]store.SessionMeta](t, out); code != 0 || len(rows) != 0 {
		t.Fatalf("list retained an excluded sidecar: %d, %s\n%s", code, out, notes)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("sidecar was removed from disk: %v", err)
	}
}
