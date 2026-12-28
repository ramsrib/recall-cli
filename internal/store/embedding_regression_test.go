package store

import (
	"database/sql"
	"errors"
	"fmt"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"modernc.org/sqlite"
	sqlite3 "modernc.org/sqlite/lib"
)

func TestWriteFileReservesWriterBeforeReuse(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.db")
	st := openFixture(t, path)
	logger := openFixture(t, path)
	if _, err := logger.db.Exec("PRAGMA busy_timeout=0"); err != nil {
		t.Fatal(err)
	}

	update := FileUpdate{Path: "/session.jsonl", Source: "claude", EmbedModel: "m",
		Chunks: []Chunk{{Source: "claude", SessionID: "s", Text: "reusable text", Embedding: []float32{1}}}}
	if err := st.ReplaceFile(update, false); err != nil {
		t.Fatal(err)
	}
	update.Chunks[0].Embedding = nil
	update.Chunks = append(update.Chunks, Chunk{Source: "claude", SessionID: "s", Text: "rewritten entry"})

	// Try to commit a query log on a separate connection after the vector
	// read and before the DELETE. A deferred transaction allows this and
	// fails the DELETE with SQLITE_BUSY_SNAPSHOT.
	err := st.writeFile(update, reuseEachModel, func(tx *sql.Tx) error {
		err := logger.LogQuery(QueryLog{Query: "concurrent query"})
		var busy *sqlite.Error
		if !errors.As(err, &busy) || busy.Code() != sqlite3.SQLITE_BUSY {
			t.Errorf("query logger during replacement: %v, want SQLITE_BUSY", err)
		}
		_, err = tx.Exec("DELETE FROM chunks WHERE file_path=?", update.Path)
		return err
	})
	if err != nil {
		t.Fatalf("file transaction failed: %v", err)
	}
	if err := logger.LogQuery(QueryLog{Query: "concurrent query"}); err != nil {
		t.Fatalf("query logger after replacement: %v", err)
	}
	rows, err := st.Candidates(Filter{}, "m")
	if err != nil || len(rows) != 1 || !reflect.DeepEqual(rows[0].Embedding, []float32{1}) {
		t.Fatalf("reused vector = %+v (%v)", rows, err)
	}
	if hits, err := st.Lexical("rewritten", Filter{}, 10); err != nil || len(hits) != 1 {
		t.Fatalf("replacement FTS = %+v (%v)", hits, err)
	}
}

func TestReusableVectorsUseFileIndexAndOnlyIncomingText(t *testing.T) {
	st := openFixture(t, filepath.Join(t.TempDir(), "index.db"))
	const target = "select \"quoted\" text"
	for _, u := range []FileUpdate{
		{Path: "/a", Source: "claude", EmbedModel: "m", Chunks: []Chunk{
			{Text: target, Embedding: []float32{1}}, {Text: "old", Embedding: []float32{2}},
			{Text: "other model", Embedding: []float32{3}}, {Text: target, Embedding: []float32{6}},
		}},
		{Path: "/b", Source: "claude", EmbedModel: "m", Chunks: []Chunk{
			{Text: target, Embedding: []float32{4}}, {Text: "unrelated file", Embedding: []float32{5}},
		}},
	} {
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
	}
	// The first copy of target is on another model, so the preferred one must
	// move ahead of it.
	if _, err := st.db.Exec("UPDATE chunks SET embed_model='other' WHERE text='other model' OR embedding=?", encodeVec([]float32{1})); err != nil {
		t.Fatal(err)
	}
	plan, err := st.db.Query("EXPLAIN QUERY PLAN "+reusableVectorsSQL, "/a", `["target"]`)
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()
	var details []string
	for plan.Next() {
		var id, parent, unused int
		var detail string
		if err := plan.Scan(&id, &parent, &unused, &detail); err != nil {
			t.Fatal(err)
		}
		details = append(details, detail)
	}
	if err := plan.Err(); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(details, "\n"); !strings.Contains(got, "USING INDEX idx_chunks_file (file_path=?)") || strings.Contains(got, "TEMP B-TREE") {
		t.Fatalf("unexpected reuse query plan:\n%s", got)
	}

	tx, err := st.db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback()
	u := FileUpdate{Path: "/a", EmbedModel: "m", Chunks: []Chunk{
		{Text: target}, {Text: target}, {Text: "unrelated file"}, {Text: "other model"},
	}}
	got, err := reusableVectors(tx, u)
	want := map[string][]storedVector{
		target:        {{encodeVec([]float32{6}), "m"}, {encodeVec([]float32{1}), "other"}},
		"other model": {{encodeVec([]float32{3}), "other"}},
	}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("reusable vectors = %v (%v), want %v", got, err, want)
	}
	if err := tx.Rollback(); err != nil {
		t.Fatal(err)
	}

	// A file that wasn't in the manifest must skip vector reuse even if an
	// orphan chunk at the same path exists.
	if _, err := st.db.Exec("DELETE FROM files WHERE path='/a'"); err != nil {
		t.Fatal(err)
	}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	n, err := st.PendingChunks("m")
	if err != nil || n != len(u.Chunks) {
		t.Fatalf("new-file pending count = %d (%v), want %d", n, err, len(u.Chunks))
	}
}

func TestRepairLegacyEmptyEmbeddings(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.db")
	old := openFixture(t, path)
	for _, path := range []string{"/affected", "/healthy"} {
		u := FileUpdate{Path: path, Source: "claude", EmbedModel: "m", Cursor: "legacy-cursor",
			Chunks: []Chunk{{Source: "claude", SessionID: path, Text: "healthy", Embedding: []float32{1}}}}
		if path == "/affected" {
			u.Chunks = append(u.Chunks, Chunk{Source: "claude", SessionID: path, Text: "empty", Embedding: []float32{1}},
				Chunk{Source: "claude", SessionID: path, Text: "missing", Embedding: []float32{1}})
		}
		if err := old.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
	}
	for _, q := range []string{
		"UPDATE chunks SET embedding=X'' WHERE text='empty'",
		"UPDATE chunks SET embedding=NULL WHERE text='missing'",
	} {
		if _, err := old.db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	st := openFixture(t, path)
	if err := st.RepairEmptyEmbeddings(); err != nil {
		t.Fatal(err)
	}
	m, err := st.Manifest()
	if err != nil || m["/affected"].EmbedModel != "" || m["/affected"].Cursor != "legacy-cursor" || m["/healthy"].EmbedModel != "m" {
		t.Fatalf("upgraded manifest = %+v (%v)", m, err)
	}
	if pending, err := st.PendingChunks("m"); err != nil || pending != 2 {
		t.Fatalf("pending after upgrade = %d (%v)", pending, err)
	}
	if hits, err := st.Lexical("empty", Filter{}, 10); err != nil || len(hits) != 1 {
		t.Fatalf("lexical hits after upgrade = %+v (%v)", hits, err)
	}
	var n int
	err = st.db.QueryRow(`SELECT COUNT(*) FROM chunks WHERE embedding IS NULL AND embed_model=''`).Scan(&n)
	if err != nil || n != 2 {
		t.Fatalf("normalized chunks = %d (%v)", n, err)
	}
	batch, err := st.PendingBatch("/affected", "m", 0, 64)
	if err != nil || len(batch) != 2 {
		t.Fatalf("recoverable batch = %+v (%v)", batch, err)
	}
	if err := st.SaveEmbeddings("/affected", "m", batch, [][]float32{{2}, {3}}, true, nil); err != nil {
		t.Fatal(err)
	}
	reopened := openFixture(t, path)
	if pending, err := reopened.PendingChunks("m"); err != nil || pending != 0 {
		t.Fatalf("pending after catch-up = %d (%v)", pending, err)
	}
	if files, err := reopened.FilesNotOnModel("m"); err != nil || files != 0 {
		t.Fatalf("files incomplete after catch-up = %d (%v)", files, err)
	}
}

func TestLegacyModelBackfillLeavesChunksForLockedRepair(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.db")
	st := openFixture(t, path)
	if err := st.ReplaceFile(FileUpdate{Path: "/legacy", Source: "claude", EmbedModel: "old",
		Chunks: []Chunk{{Source: "claude", Text: "embedded", Embedding: []float32{1}}, {Text: "pending"}},
	}, false); err != nil {
		t.Fatal(err)
	}
	if err := st.SetMeta("embed_model", "old"); err != nil {
		t.Fatal(err)
	}
	for _, q := range []string{
		"UPDATE files SET embed_model=NULL",
		"UPDATE chunks SET embed_model=NULL",
		`CREATE TRIGGER forbid_chunk_updates BEFORE UPDATE ON chunks BEGIN
			SELECT RAISE(ABORT, 'Open must never rewrite chunks');
		END`,
	} {
		if _, err := st.db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	st = openFixture(t, path)
	if rows, err := st.Candidates(Filter{}, "old"); err != nil || len(rows) != 1 || rows[0].Text != "embedded" {
		t.Fatalf("legacy vectors before locked upgrade = %v (%v)", rows, err)
	}
	if n, err := st.PendingChunks("old"); err != nil || n != 1 {
		t.Fatalf("legacy pending count before locked upgrade = %d (%v)", n, err)
	}
	if _, err := st.db.Exec("DROP TRIGGER forbid_chunk_updates"); err != nil {
		t.Fatal(err)
	}
	if err := st.RepairEmptyEmbeddings(); err != nil {
		t.Fatal(err)
	}
	if rows, err := st.Candidates(Filter{}, "old"); err != nil || len(rows) != 1 || rows[0].Text != "embedded" {
		t.Fatalf("legacy vectors after locked upgrade = %v (%v)", rows, err)
	}
	if n, err := st.PendingChunks("old"); err != nil || n != 1 {
		t.Fatalf("legacy pending count after locked upgrade = %d (%v)", n, err)
	}
}

func TestSaveEmbeddingsRollsBackWhenCheckpointFails(t *testing.T) {
	st := openFixture(t, filepath.Join(t.TempDir(), "index.db"))
	u := FileUpdate{Path: "/session.jsonl", Source: "claude", EmbedModel: "m",
		Chunks: []Chunk{{Source: "claude", SessionID: "session", Text: "Pending text"}}}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	run := IndexRun{Status: "running", Model: "m", PendingChunks: 1, Skipped: 1}
	if err := st.LogIndexRun(&run); err != nil {
		t.Fatal(err)
	}
	if _, err := st.db.Exec(`CREATE TRIGGER reject_checkpoint BEFORE INSERT ON index_runs
		BEGIN SELECT RAISE(ABORT,'checkpoint rejected'); END`); err != nil {
		t.Fatal(err)
	}
	batch, err := st.PendingBatch(u.Path, "m", 0, 64)
	if err != nil || len(batch) != 1 {
		t.Fatalf("fixture batch = %+v (%v)", batch, err)
	}
	run.PendingChunks, run.Chunks, run.Skipped, run.Remodeled = 0, 1, 0, 1
	if err := st.SaveEmbeddings(u.Path, "m", batch, [][]float32{{1}}, true, &run); err == nil ||
		!strings.Contains(err.Error(), "checkpoint rejected") {
		t.Fatalf("batch with rejected checkpoint: %v", err)
	}
	if n, err := st.PendingChunks("m"); err != nil || n != 1 {
		t.Fatalf("pending after rollback = %d (%v)", n, err)
	}
	if n, err := st.FilesNotOnModel("m"); err != nil || n != 1 {
		t.Fatalf("incomplete files after rollback = %d (%v)", n, err)
	}
	if runs, err := st.RecentIndexRuns(10); err != nil || len(runs) != 1 ||
		runs[0].Chunks != 0 || runs[0].PendingChunks != 1 || runs[0].Skipped != 1 {
		t.Fatalf("history after rollback = %+v (%v)", runs, err)
	}
}

func openFixture(t *testing.T, path string) *Store {
	t.Helper()
	st, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	return st
}

// Each case is one text's copies in a file, as "model:vector" in row order
// ("" has no vector). The default model is "new".
func TestRewriteKeepsAVectorOfEachModel(t *testing.T) {
	for _, tc := range []struct {
		name     string
		stored   []string
		copies   int // in the new text, or added by an append
		appended bool
		want     []string
	}{
		{"no vectors", []string{"", ""}, 2, false, []string{"", ""}},
		{"default model only", []string{"new:1", "new:1"}, 3, false, []string{"new:1", "new:1", "new:1"}},
		{"other model only", []string{"old:1"}, 2, false, []string{"old:1", "old:1"}},
		{"both models", []string{"old:1", "new:2"}, 2, false, []string{"new:2", "old:1"}},
		{"both models, more copies", []string{"new:1", "old:2"}, 4, false, []string{"new:1", "old:2", "new:1", "new:1"}},
		{"uneven copies, fewer left", []string{"new:1", "new:1", "new:1", "old:2"}, 2, false, []string{"new:1", "old:2"}},
		{"some copies without a vector", []string{"", "old:1", "new:2"}, 3, false, []string{"new:2", "old:1", "new:2"}},
		{"three models", []string{"older:1", "old:2", "new:3"}, 3, false, []string{"new:3", "older:1", "old:2"}},
		{"two models, neither the default", []string{"older:1", "old:2"}, 3, false, []string{"older:1", "old:2", "older:1"}},
		{"fewer copies than models", []string{"old:1", "new:2"}, 1, false, []string{"new:2"}},
		{"append to both models", []string{"old:1", "new:2"}, 2, true, []string{"old:1", "new:2", "new:2", "new:2"}},
		{"append to the other model", []string{"old:1"}, 1, true, []string{"old:1", "old:1"}},
	} {
		for _, compressed := range []bool{false, true} {
			if compressed && tc.appended {
				continue
			}
			t.Run(fmt.Sprintf("%s/compressed=%t", tc.name, compressed), func(t *testing.T) {
				st := openFixture(t, filepath.Join(t.TempDir(), "index.db"))
				u := FileUpdate{Path: "/a", Source: "codex", EmbedModel: "new", Chunks: make([]Chunk, len(tc.stored))}
				for i := range u.Chunks {
					u.Chunks[i].Text = "same"
				}
				if err := st.ReplaceFile(u, false); err != nil {
					t.Fatal(err)
				}
				for i, v := range tc.stored {
					if model, vec, ok := strings.Cut(v, ":"); ok {
						if _, err := st.db.Exec("UPDATE chunks SET embed_model=?, embedding=? WHERE id=(SELECT id FROM chunks ORDER BY id LIMIT 1 OFFSET ?)",
							model, []byte(vec), i); err != nil {
							t.Fatal(err)
						}
					}
				}
				u.Chunks = make([]Chunk, tc.copies)
				for i := range u.Chunks {
					u.Chunks[i].Text = "same"
				}
				var err error
				if tc.appended {
					manifest, manifestErr := st.Manifest()
					if manifestErr != nil {
						t.Fatal(manifestErr)
					}
					err = st.AppendFile(u, manifest[u.Path], "")
				} else {
					if compressed {
						u.Path, u.ReuseFromPath = "/a.zst", "/a"
					}
					err = st.ReplaceFile(u, !compressed)
				}
				if err != nil {
					t.Fatal(err)
				}
				rows, err := st.db.Query("SELECT CASE embed_model WHEN '' THEN '' ELSE embed_model||':'||CAST(embedding AS TEXT) END FROM chunks WHERE file_path=? ORDER BY id", u.Path)
				if err != nil {
					t.Fatal(err)
				}
				defer rows.Close()
				var got []string
				for rows.Next() {
					var v string
					if err := rows.Scan(&v); err != nil {
						t.Fatal(err)
					}
					got = append(got, v)
				}
				if err := rows.Err(); err != nil || !reflect.DeepEqual(got, tc.want) {
					t.Fatalf("vectors = %q (%v), want %q", got, err, tc.want)
				}
			})
		}
	}
}
