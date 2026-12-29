package store

import (
	"errors"
	"path/filepath"
	"testing"
)

func TestAppendFileRefusesRowChangedSinceRead(t *testing.T) {
	st, err := Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	chunk := func(text string) []Chunk { return []Chunk{{Source: "claude", Text: text, Embedding: []float32{1}}} }
	u := FileUpdate{Path: "/s.jsonl", Source: "claude", EmbedModel: "m", MtimeNs: 1, Size: 10, IndexedAt: 100, Cursor: "c1", Chunks: chunk("a")}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	read, _ := st.Manifest()

	// Another indexer (an older build that leaves cursor alone) re-indexes the
	// grown file meanwhile, in the same second, so every column matches; only
	// the chunks differ.
	old := u
	old.Chunks = append(chunk("a"), chunk("b")...)
	if err := st.ReplaceFile(old, true); err != nil {
		t.Fatal(err)
	}

	tail := u
	tail.IndexedAt, tail.Cursor, tail.Chunks = 300, "c2", chunk("b")
	if err := st.AppendFile(tail, read["/s.jsonl"], ""); !errors.Is(err, ErrStale) {
		t.Fatalf("err=%v, want ErrStale", err)
	}
	if _, n, _ := st.Counts(); n != 2 {
		t.Fatalf("stale append wrote chunks: %d chunks, want 2", n)
	}

	// Appending against the current row goes through.
	read, _ = st.Manifest()
	if err := st.AppendFile(tail, read["/s.jsonl"], ""); err != nil {
		t.Fatal(err)
	}
	if _, n, _ := st.Counts(); n != 3 {
		t.Fatalf("%d chunks after append, want 3", n)
	}
}

func TestSummaryCacheRespectsExplicitModel(t *testing.T) {
	st, err := Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	if err := st.SetSummary("claude", "s1", 100, "model-a", "Gist: A", 1); err != nil {
		t.Fatal(err)
	}
	if got, hit, err := st.GetSummary("claude", "s1", 100, ""); err != nil || !hit || got != "Gist: A" {
		t.Fatalf("default model lookup = %q, %t (%v)", got, hit, err)
	}
	if got, hit, err := st.GetSummary("claude", "s1", 100, "model-a"); err != nil || !hit || got != "Gist: A" {
		t.Fatalf("matching model lookup = %q, %t (%v)", got, hit, err)
	}
	if _, hit, err := st.GetSummary("claude", "s1", 100, "model-b"); err != nil || hit {
		t.Fatalf("different model unexpectedly hit cache: hit=%t err=%v", hit, err)
	}
	if _, hit, err := st.GetSummary("claude", "s1", 200, "model-a"); err != nil || hit {
		t.Fatalf("stale mtime unexpectedly hit cache: hit=%t err=%v", hit, err)
	}
}

func TestSessionByIDPrefersNewestAndEmptyListsNonNil(t *testing.T) {
	st, err := Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	if sessions, err := st.ListSessions(Filter{}); err != nil || sessions == nil || len(sessions) != 0 {
		t.Fatalf("empty ListSessions = %#v (%v)", sessions, err)
	}
	if queries, err := st.RecentQueries(10); err != nil || queries == nil || len(queries) != 0 {
		t.Fatalf("empty RecentQueries = %#v (%v)", queries, err)
	}
	if runs, err := st.RecentIndexRuns(10); err != nil || runs == nil || len(runs) != 0 {
		t.Fatalf("empty RecentIndexRuns = %#v (%v)", runs, err)
	}

	if err := st.UpsertSession(SessionRow{Path: "/older", Source: "codex", SessionID: "dup", LastTs: 100, Mode: "interactive"}); err != nil {
		t.Fatal(err)
	}
	if err := st.UpsertSession(SessionRow{Path: "/newer", Source: "codex", SessionID: "dup", LastTs: 200, Mode: "interactive"}); err != nil {
		t.Fatal(err)
	}
	_, _, path, ok, err := st.SessionByID("dup")
	if err != nil || !ok || path != "/newer" {
		t.Fatalf("SessionByID = %q, ok=%t (%v), want /newer", path, ok, err)
	}
	if sessions, err := st.ListSessions(Filter{}); err != nil || len(sessions) != 1 || sessions[0].Path != "/newer" {
		t.Fatalf("ListSessions should return a session once, at its newest path: %+v (%v)", sessions, err)
	}
	if err := st.Pin("codex", "dup", 300); err != nil {
		t.Fatal(err)
	}
	if src, ok, err := st.PinnedSourceByID("dup"); err != nil || !ok || src != "codex" {
		t.Fatalf("PinnedSourceByID = %q, ok=%t (%v)", src, ok, err)
	}
}

// An older version recorded the file's modification time as a session's last
// activity, which a copy or restore resets.
func TestSinceIgnoresActivityRecordedByOlderVersions(t *testing.T) {
	st, err := Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	const path = "/copied"
	if err := st.ReplaceFile(FileUpdate{Path: path, Source: "claude", Chunks: []Chunk{
		{Source: "claude", SessionID: "s", Role: "user", Text: "pangolin", Ts: 100},
	}}, false); err != nil {
		t.Fatal(err)
	}
	if err := st.UpsertSession(SessionRow{Path: path, Source: "claude", SessionID: "s", LastTs: 500}); err != nil {
		t.Fatal(err)
	}
	if err := st.SetSummary("claude", "s", 1, "m", "Gist: about a pangolin", 1); err != nil {
		t.Fatal(err)
	}
	hits := func(since int64) int { // 1 for the message and its summary, 0 for neither
		rows, err := st.Lexical("pangolin", Filter{Since: since}, 10)
		if err != nil {
			t.Fatal(err)
		}
		summaries := 0
		if err := st.eachSummary("pangolin", Filter{Since: since}, func(Row) bool { summaries++; return true }); err != nil {
			t.Fatal(err)
		}
		if summaries != len(rows) {
			t.Errorf("since %d: %d summaries for %d messages", since, summaries, len(rows))
		}
		return len(rows)
	}
	if n := hits(400); n != 1 {
		t.Errorf("%d hits for a session active since, want 1", n)
	}
	if _, err := st.db.Exec(`UPDATE sessions SET title_version=?`, sessionTitleVersion-1); err != nil {
		t.Fatal(err)
	}
	if n := hits(400); n != 0 {
		t.Errorf("%d hits by an older version's time, want 0", n)
	}
	if n := hits(100); n != 1 {
		t.Errorf("%d hits by the message's own time, want 1", n)
	}
}
