package store

import (
	"path/filepath"
	"reflect"
	"testing"
)

func TestMigrateModesAndFilterInSQL(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.db")
	st := openFixture(t, path)
	for _, id := range []string{"exec", "blank", "missing"} {
		u := FileUpdate{Path: "/" + id, Source: "claude", EmbedModel: "m",
			Chunks: []Chunk{{Source: "claude", SessionID: id, Text: "searchable", Embedding: []float32{1}}}}
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
	}

	// Recreate the old schema with an exec registry row, an empty mode, and
	// a file absent from the registry. No transcript paths exist on disk.
	for _, q := range []string{
		`DROP INDEX idx_files_mode_model`,
		`DROP INDEX idx_interactive_files_model`,
		`ALTER TABLE files DROP COLUMN mode`,
		`DELETE FROM meta WHERE key='mode_backfilled_v1'`,
		`CREATE TRIGGER forbid_chunk_updates BEFORE UPDATE ON chunks BEGIN
			SELECT RAISE(ABORT, 'Open must never rewrite chunks');
		END`,
		`INSERT INTO sessions(path, source, session_id, mode, mtime_ns, size)
			VALUES('/exec','claude','exec','exec',0,0), ('/blank','claude','blank','',0,0)`,
	} {
		if _, err := st.db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	st = openFixture(t, path)
	if done, err := st.GetMeta("mode_backfilled_v1"); err != nil || done != "1" {
		t.Fatalf("mode migration marker = %q (%v)", done, err)
	}
	var n int
	if err := st.db.QueryRow(`SELECT COUNT(*) FROM pragma_index_info('idx_files_mode_model')
		WHERE (seqno=0 AND name='mode') OR (seqno=1 AND name='embed_model')`).Scan(&n); err != nil || n != 2 {
		t.Fatalf("mode/model index column count = %d (%v)", n, err)
	}
	if err := st.db.QueryRow(`SELECT COUNT(*) FROM pragma_table_info('chunks') WHERE name='mode'`).Scan(&n); err != nil || n != 0 {
		t.Fatalf("chunks.mode should be absent: %d (%v)", n, err)
	}
	if _, err := st.db.Exec(`UPDATE sessions SET mode='interactive' WHERE path='/exec'`); err != nil {
		t.Fatal(err)
	}
	// Databases opened by the earlier implementation may already have a
	// chunks.mode column. Its stale default must not drive filtering or
	// force a table rebuild on the next Open.
	if _, err := st.db.Exec(`ALTER TABLE chunks ADD COLUMN mode TEXT NOT NULL DEFAULT 'interactive'`); err != nil {
		t.Fatal(err)
	}
	st = openFixture(t, path)

	all := map[string]string{"/exec": "exec", "/blank": "interactive", "/missing": "interactive"}
	filtered := map[string]string{"/blank": "interactive", "/missing": "interactive"}
	for path, want := range all {
		var mode string
		if err := st.db.QueryRow(`SELECT mode FROM files WHERE path=?`, path).Scan(&mode); err != nil || mode != want {
			t.Errorf("%s file mode = %q (%v), want %q", path, mode, err, want)
		}
	}
	check := func(query string, rows []Row, want map[string]string, err error) {
		t.Helper()
		got := make(map[string]string)
		for _, r := range rows {
			got[r.Path] = r.Mode
		}
		if err != nil || len(rows) != len(want) || !reflect.DeepEqual(got, want) {
			t.Errorf("%s returned %v (%v), want %v", query, got, err, want)
		}
	}
	for _, exclude := range []bool{false, true} {
		f := Filter{Source: "claude", ExcludeExec: exclude}
		want := all
		if exclude {
			want = filtered
		}
		rows, err := st.Candidates(f, "m")
		check("Candidates", rows, want, err)
		rows, err = st.Lexical("searchable", f, 10)
		check("Lexical", rows, want, err)
		hits, err := st.SessionsMatching("searchable", f)
		rows = nil
		for _, paths := range hits {
			for _, hit := range paths {
				rows = append(rows, hit.Row)
			}
		}
		check("SessionsMatching", rows, want, err)
	}
}

func TestAppendModeAndRetitlePreserveVectors(t *testing.T) {
	st := openFixture(t, filepath.Join(t.TempDir(), "index.db"))
	u := FileUpdate{Path: "/session", Source: "claude", EmbedModel: "m",
		Chunks: []Chunk{{Source: "claude", Title: "Old", Text: "raw\x00text", Embedding: []float32{1}}}}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	m, err := st.Manifest()
	if err != nil {
		t.Fatal(err)
	}
	u.Mode = "exec"
	u.Chunks[0].Title, u.Chunks[0].Embedding = "New", nil
	if err := st.AppendFile(u, m[u.Path], "New"); err != nil {
		t.Fatal(err)
	}
	rows, err := st.Candidates(Filter{}, "m")
	if err != nil || len(rows) != 2 {
		t.Fatalf("vectors after retitle = %v (%v)", rows, err)
	}
	for _, r := range rows {
		if r.Mode != "exec" || r.Title != "New" || r.Text != "raw\x00text" || !reflect.DeepEqual(r.Embedding, []float32{1}) {
			t.Errorf("row after mode update and retitle = %+v", r)
		}
	}
}

func TestPendingCountsUseActualChunkModels(t *testing.T) {
	st := openFixture(t, filepath.Join(t.TempDir(), "index.db"))
	for _, u := range []FileUpdate{
		{Path: "/complete", Source: "claude", EmbedModel: "m", Chunks: []Chunk{
			{Text: "ready", Embedding: []float32{1}},
		}},
		{Path: "/partial", Source: "claude", EmbedModel: "m", Chunks: []Chunk{
			{Text: "ready", Embedding: []float32{1}}, {Text: "pending"}, {Text: "wrong model", Embedding: []float32{1}},
		}},
		{Path: "/exec", Source: "claude", Mode: "exec", Chunks: []Chunk{{Text: "optional"}}},
	} {
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
	}
	for _, q := range []string{
		`UPDATE files SET embed_model='' WHERE path='/complete'`,
		`UPDATE files SET embed_model='m' WHERE path='/partial'`,
		`UPDATE chunks SET embed_model='old' WHERE text='wrong model'`,
	} {
		if _, err := st.db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	if got, err := st.PendingChunks("m"); err != nil || got != 2 {
		t.Fatalf("pending with stale manifest before the audit = %d (%v), want 2", got, err)
	}
	if err := st.RepairEmptyEmbeddings(); err != nil {
		t.Fatal(err)
	}
	// Once verified, a later writer cannot claim that the partial file is
	// complete or silently change a chunk of a complete file.
	for _, q := range []string{
		`UPDATE files SET embed_model='m' WHERE path IN ('/partial','/complete')`,
		`UPDATE chunks SET embed_model='old' WHERE file_path='/complete'`,
		`UPDATE chunks SET embed_model='m' WHERE file_path='/complete'`,
	} {
		if _, err := st.db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	for _, path := range []string{"/partial", "/complete"} {
		var model string
		if err := st.db.QueryRow("SELECT embed_model FROM files WHERE path=?", path).Scan(&model); err != nil || model != "" {
			t.Errorf("unverified model on %s = %q (%v)", path, model, err)
		}
	}

	for _, tc := range []struct {
		includeExec bool
		count       int
		files       []PendingFile
	}{
		{false, 2, []PendingFile{{Path: "/partial", Source: "claude", Mode: "interactive", Chunks: 2}}},
		{true, 3, []PendingFile{
			{Path: "/partial", Source: "claude", Mode: "interactive", Chunks: 2},
			{Path: "/exec", Source: "claude", Mode: "exec", Chunks: 1},
		}},
	} {
		if got, err := st.PendingChunksAll("m", tc.includeExec); err != nil || got != tc.count {
			t.Errorf("pending with includeExec=%t: %d (%v), want %d", tc.includeExec, got, err, tc.count)
		}
		if got, err := st.PendingFiles("m", tc.includeExec); err != nil || !reflect.DeepEqual(got, tc.files) {
			t.Errorf("queue with includeExec=%t: %v (%v), want %v", tc.includeExec, got, err, tc.files)
		}
	}
}

func TestOpenMigratedDBWhileWriterHoldsLock(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.db")
	st := openFixture(t, path)
	if err := st.SetMeta("embed_model", "m"); err != nil {
		t.Fatal(err)
	}
	if err := st.ReplaceFile(FileUpdate{
		Path: "/session", Source: "claude", EmbedModel: "m",
		Chunks: []Chunk{{Source: "claude", SessionID: "s1", Text: "hello", Embedding: []float32{1}}},
	}, false); err != nil {
		t.Fatal(err)
	}

	// Hold the SQLite write lock on a separate connection (simulating a long
	// DDL/index-build transaction in `recall index`).
	holder, err := openDatabase(path, "_txlock=immediate&_pragma=busy_timeout%3D100")
	if err != nil {
		t.Fatal(err)
	}
	defer holder.Close()
	tx, err := holder.Begin()
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback()

	// Opening an already-migrated DB must not need the write lock.
	db, err := openDatabase(path, "_txlock=immediate&_pragma=busy_timeout%3D100")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	reader := &Store{db: db}
	if err := reader.init(); err != nil {
		t.Fatalf("Open(init) blocked on active writer: %v", err)
	}
	if rows, err := reader.Candidates(Filter{ExcludeExec: true}, "m"); err != nil || len(rows) != 1 {
		t.Fatalf("read while writer locked: rows=%d err=%v", len(rows), err)
	}
}

func TestWithReadSnapshotIsolatesConcurrentChunkReplacement(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.db")
	writer := openFixture(t, path)
	if err := writer.ReplaceFile(FileUpdate{
		Path: "/session", Source: "claude", EmbedModel: "m",
		Chunks: []Chunk{{Source: "claude", SessionID: "s1", Ts: 100, Text: "original version", Embedding: []float32{1, 0}}},
	}, false); err != nil {
		t.Fatal(err)
	}
	reader := openFixture(t, path)

	var seenID int64
	if err := reader.WithReadSnapshot(func() error {
		// Establish the WAL read snapshot with a vector scan.
		if err := reader.ScanEmbeddings(Filter{}, "m", func(id int64, _, _, _, _ string, _ int64, _ []byte) error {
			seenID = id
			return nil
		}); err != nil {
			return err
		}
		// Concurrently replace the chunk with the same ID, session, and timestamp
		// but completely different text on a second connection.
		if err := writer.ReplaceFile(FileUpdate{
			Path: "/session", Source: "claude", EmbedModel: "m",
			Chunks: []Chunk{{Source: "claude", SessionID: "s1", Ts: 100, Text: "replaced version", Embedding: []float32{0, 1}}},
		}, false); err != nil {
			return err
		}
		// Both lexical search and row hydration inside the snapshot must still see
		// the original point-in-time text, never the replacement.
		lex, err := reader.Lexical(`"replaced"`, Filter{}, 10)
		if err != nil {
			return err
		}
		if len(lex) != 0 {
			t.Fatalf("snapshot leaked concurrent lexical replacement: %+v", lex)
		}
		rows, err := reader.RowsByIDs([]int64{seenID})
		if err != nil {
			return err
		}
		if r := rows[seenID]; r.Text != "original version" {
			t.Fatalf("snapshot leaked concurrent hydration replacement: got %q", r.Text)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	// After the snapshot ends, the reader sees the committed replacement.
	rows, err := reader.RowsByIDs([]int64{seenID})
	if err != nil || rows[seenID].Text != "replaced version" {
		t.Fatalf("post-snapshot read = %+v (%v)", rows, err)
	}
}
