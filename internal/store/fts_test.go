package store

import (
	"path/filepath"
	"testing"
)

func lexicalIDs(t *testing.T, st *Store, match string) []string {
	t.Helper()
	rows, err := st.Lexical(match, Filter{}, 10)
	if err != nil {
		t.Fatalf("%s: %v", match, err)
	}
	var ids []string
	for i, r := range rows {
		if r.LexScore <= 0 || i > 0 && r.LexScore > rows[i-1].LexScore {
			t.Errorf("%s: scores must be positive and descending: %v after %v", match, r.LexScore, rows[max(0, i-1)].LexScore)
		}
		ids = append(ids, r.SessionID)
	}
	return ids
}

func checkFTSIntegrity(t *testing.T, st *Store) {
	t.Helper()
	for _, q := range []string{
		`INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')`,
		// rank=1 also compares the index with the chunks table.
		`INSERT INTO chunks_fts(chunks_fts, rank) VALUES('integrity-check', 1)`,
	} {
		if _, err := st.db.Exec(q); err != nil {
			t.Fatalf("full-text index out of sync with chunks: %v (%s)", err, q)
		}
	}
}

func TestFTSMatchesTitleProjectAndStems(t *testing.T) {
	st := openFixture(t, filepath.Join(t.TempDir(), "index.db"))
	add := func(id, project, title, text string) FileUpdate {
		t.Helper()
		u := FileUpdate{Path: "/" + id, Source: "claude", EmbedModel: "m",
			Chunks: []Chunk{{Source: "claude", SessionID: id, Project: project, Title: title, Text: text}}}
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
		return u
	}
	add("in-text", "/p/x", "other", "peony")
	add("in-project", "/p/peony", "other", "words")
	titled := add("in-title", "/p/x", "peony", "words")
	add("stemmed", "/p/x", "other", "renaming the upgrades")

	if got := lexicalIDs(t, st, "peony"); len(got) != 3 || got[0] != "in-title" || got[1] != "in-project" || got[2] != "in-text" {
		t.Errorf("title should outrank project, and project text: %v", got)
	}
	if hits, err := st.SessionsMatching("peony", Filter{}); err != nil || len(hits) != 3 ||
		hits["claude\x00in-title"]["/in-title"].Score <= hits["claude\x00in-text"]["/in-text"].Score {
		t.Errorf("--all hits should use the same columns and weights: %+v (%v)", hits, err)
	}
	for _, q := range []string{"rename", "renamed", "upgrade"} {
		if got := lexicalIDs(t, st, q); len(got) != 1 || got[0] != "stemmed" {
			t.Errorf("%s should match by stem: %v", q, got)
		}
	}

	m, err := st.Manifest()
	if err != nil {
		t.Fatal(err)
	}
	titled.Chunks = nil
	if err := st.AppendFile(titled, m[titled.Path], "dahlia"); err != nil {
		t.Fatal(err)
	}
	if got := lexicalIDs(t, st, "title : peony"); len(got) != 0 {
		t.Errorf("old title still matches after a retitle: %v", got)
	}
	if got := lexicalIDs(t, st, "dahlia"); len(got) != 1 || got[0] != "in-title" {
		t.Errorf("new title should match after a retitle: %v", got)
	}
	checkFTSIntegrity(t, st)
	batch, err := st.PendingBatch(titled.Path, "m", 0, 10)
	if err != nil || len(batch) != 1 {
		t.Fatalf("pending chunks = %+v (%v)", batch, err)
	}
	if err := st.SaveEmbeddings(titled.Path, "m", batch, [][]float32{{1}}, true, nil); err != nil {
		t.Fatal(err)
	}
	checkFTSIntegrity(t, st)
	if err := st.DeleteFile(titled.Path); err != nil {
		t.Fatal(err)
	}
	if got := lexicalIDs(t, st, "dahlia"); len(got) != 0 {
		t.Errorf("deleted file still matches: %v", got)
	}
	checkFTSIntegrity(t, st)
}

// makeLegacyFTS rewinds a database to the single-column, unstemmed index.
func makeLegacyFTS(t *testing.T, st *Store) {
	t.Helper()
	for _, q := range []string{
		`DROP TRIGGER chunks_ai`, `DROP TRIGGER chunks_ad`, `DROP TRIGGER chunks_au`, `DROP TABLE chunks_fts`,
		`CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='id')`,
		`CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
			INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END`,
		`CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
			INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', old.id, old.text); END`,
	} {
		if _, err := st.db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
}

func TestLegacyFTSIsRebuiltOnceTheDatabaseIsFree(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.db")
	st := openFixture(t, path)
	makeLegacyFTS(t, st)
	u := FileUpdate{Path: "/s", Source: "claude", EmbedModel: "m", Chunks: []Chunk{
		{Source: "claude", SessionID: "s", Title: "Dahlia", Text: "renaming things"}}}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	// NULL metadata, as the schema allows, must survive the rebuild and a delete.
	if _, err := st.db.Exec(`INSERT INTO chunks(file_path, source, text) VALUES('/s', 'claude', 'bare')`); err != nil {
		t.Fatal(err)
	}
	if got := lexicalIDs(t, st, "dahlia OR rename"); len(got) != 0 {
		t.Fatalf("fixture is not a legacy index: %v", got)
	}

	tx, err := st.db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	db, err := openDatabase(path, "_txlock=immediate&_pragma=busy_timeout%3D50")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	busy := &Store{db: db}
	if err := busy.init(); err != nil {
		t.Fatalf("a legacy index should stay usable while another process writes: %v", err)
	}
	if got := lexicalIDs(t, busy, "renaming"); len(got) != 1 {
		t.Errorf("search on the legacy index = %v", got)
	}
	if hits, err := busy.SessionsMatching("renaming", Filter{}); err != nil || hits["claude\x00s"]["/s"].Score <= 0 {
		t.Errorf("--all search on the legacy index = %+v (%v)", hits, err)
	}
	if err := tx.Rollback(); err != nil {
		t.Fatal(err)
	}

	upgraded := openFixture(t, path)
	for _, q := range []string{"title : dahlia", "rename"} {
		if got := lexicalIDs(t, upgraded, q); len(got) != 1 || got[0] != "s" {
			t.Errorf("%s after the upgrade = %v", q, got)
		}
	}
	checkFTSIntegrity(t, upgraded)
	if err := upgraded.DeleteFile("/s"); err != nil {
		t.Fatal(err)
	}
	checkFTSIntegrity(t, upgraded)
}

func TestMigrateCommitsBeforeFTSRebuild(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.db")
	st := openFixture(t, path)
	makeLegacyFTS(t, st)
	u := FileUpdate{Path: "/s", Source: "claude", EmbedModel: "m", Chunks: []Chunk{
		{Source: "claude", SessionID: "s", Title: "Dahlia", Text: "renaming things"},
	}}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	// Rewind to a v0.3.0-shaped DB: no files.mode column and legacy chunks_fts.
	for _, q := range []string{
		`DROP INDEX idx_files_mode_model`,
		`DROP INDEX idx_interactive_files_model`,
		`ALTER TABLE files DROP COLUMN mode`,
		`DELETE FROM meta WHERE key='mode_backfilled_v1'`,
	} {
		if _, err := st.db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}

	// Simulate the first process having committed migrate() and now holding
	// the write lock during the slower ensureFTS() rebuild.
	if err := st.migrate(); err != nil {
		t.Fatal(err)
	}
	tx, err := st.db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback()

	// A second process opening the DB while the rebuild holds the write lock
	// must see files.mode already migrated, skip the busy FTS rebuild, and search.
	db, err := openDatabase(path, "_txlock=immediate&_pragma=busy_timeout%3D50")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	reader := &Store{db: db}
	if err := reader.init(); err != nil {
		t.Fatalf("second reader failed during FTS rebuild: %v", err)
	}
	if got := lexicalIDs(t, reader, "renaming"); len(got) != 1 || got[0] != "s" {
		t.Fatalf("search during FTS rebuild = %v, want [s]", got)
	}
}
