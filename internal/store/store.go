// Package store is the SQLite-backed index: a per-file freshness manifest, the
// chunk table (text + float32 embedding BLOB), and an FTS5 full-text mirror.
// Vector search is brute-force cosine in Go; full-text is FTS5/BM25. There is
// no cgo and no extension — pure modernc.org/sqlite.
package store

import (
	"database/sql"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"strings"

	_ "modernc.org/sqlite"
)

type Store struct{ db *sql.DB }

// DefaultPath is ~/.config/recall/index.db (created if missing).
func DefaultPath() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	dir := filepath.Join(home, ".config", "recall")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	return filepath.Join(dir, "index.db"), nil
}

func Open(path string) (*Store, error) {
	if path != ":memory:" {
		if f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o600); err == nil {
			_ = f.Close()
		}
	}
	// All explicit transactions in the store write. Reserve the write lock at
	// BEGIN so reads inside a transaction can't become a stale WAL snapshot
	// while another process logs a query or updates the sessions registry.
	db, err := openDatabase(path, "_txlock=immediate&_pragma=busy_timeout%3D5000")
	if err != nil {
		return nil, err
	}
	s := &Store{db: db}
	if err := s.init(); err != nil {
		db.Close()
		return nil, err
	}
	return s, nil
}

func openDatabase(path, options string) (*sql.DB, error) {
	dsn := url.URL{Scheme: "file", RawQuery: options}
	if path == ":memory:" {
		dsn.Opaque = path
	} else {
		var err error
		dsn.Path, err = filepath.Abs(path)
		if err != nil {
			return nil, err
		}
	}
	db, err := sql.Open("sqlite", dsn.String())
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1) // modernc: single writer, avoids lock churn
	return db, nil
}

func (s *Store) Close() error { return s.db.Close() }

func (s *Store) init() error {
	stmts := []string{
		`PRAGMA journal_mode=WAL;`,
		`PRAGMA synchronous=NORMAL;`,
		`CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);`,
		// embed_model is set when the file's chunks all have the same model.
		`CREATE TABLE IF NOT EXISTS files (
			path TEXT PRIMARY KEY, source TEXT NOT NULL,
			mtime_ns INTEGER NOT NULL, size INTEGER NOT NULL, indexed_at INTEGER NOT NULL,
			embed_model TEXT);`,
		// embed_model on each chunk lets the semantic path compare only vectors
		// from one model — cosine across different model spaces is meaningless.
		`CREATE TABLE IF NOT EXISTS chunks (
			id INTEGER PRIMARY KEY,
			file_path TEXT NOT NULL, source TEXT NOT NULL, session_id TEXT,
			project TEXT, title TEXT, ts INTEGER, role TEXT, text TEXT NOT NULL,
			embedding BLOB, embed_model TEXT);`,
		`CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_path);`,
		`CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);`,
		`CREATE INDEX IF NOT EXISTS idx_chunks_ts ON chunks(ts);`,
		// Every search is logged here (best-effort, non-optional). Feeds future
		// analytics, real-usage eval sets, and "what did I search for" history.
		`CREATE TABLE IF NOT EXISTS queries (
			id INTEGER PRIMARY KEY,
			ts INTEGER NOT NULL,          -- when the search ran (unix seconds)
			query TEXT NOT NULL,
			mode TEXT NOT NULL,           -- hybrid|semantic|lexical|all
			source TEXT, project TEXT, since INTEGER, lim INTEGER,
			model TEXT,                   -- embedding model used ('' for lexical/all)
			n_results INTEGER NOT NULL,
			top_sessions TEXT,            -- JSON array of "source/session_id", best first
			duration_ms INTEGER);`,
		`CREATE INDEX IF NOT EXISTS idx_queries_ts ON queries(ts);`,
		// Every `recall index` is logged here too, whoever ran it (a person,
		// the scheduled job, an agent, a GUI client): what it did and what it
		// cost. See runs.go.
		`CREATE TABLE IF NOT EXISTS index_runs (
			id INTEGER PRIMARY KEY,
			started_at INTEGER NOT NULL,  -- unix seconds
			duration_ms INTEGER NOT NULL,
			embed_ms INTEGER NOT NULL,    -- of which waiting on the embedder
			status TEXT NOT NULL,         -- running|ok|error|interrupted|locked
			error TEXT,
			model TEXT NOT NULL, host TEXT NOT NULL,
			interactive INTEGER NOT NULL, -- 1 if stderr was a terminal
			n_new INTEGER NOT NULL, n_appended INTEGER NOT NULL, n_changed INTEGER NOT NULL,
			n_remodeled INTEGER NOT NULL, n_skipped INTEGER NOT NULL, n_deleted INTEGER NOT NULL,
			chunks INTEGER NOT NULL,
			files TEXT,                   -- JSON: the costliest files, slowest first
			text_completed_at INTEGER,
			pending_chunks INTEGER NOT NULL DEFAULT 0,
			embed_error TEXT NOT NULL DEFAULT '');`,
		`CREATE INDEX IF NOT EXISTS idx_index_runs_started ON index_runs(started_at);`,
		// Pinned sessions (manager UX). Keyed by source+session_id; pinned_at
		// drives "most-recently-pinned first" ordering in the pinned group.
		`CREATE TABLE IF NOT EXISTS pins (
			source TEXT NOT NULL, session_id TEXT NOT NULL,
			pinned_at INTEGER NOT NULL,
			PRIMARY KEY(source, session_id));`,
		// Cached per-session summaries (generated by `recall summary` via codex).
		// file_mtime_ns invalidates the cache when the transcript changes.
		`CREATE TABLE IF NOT EXISTS summaries (
			source TEXT NOT NULL, session_id TEXT NOT NULL,
			file_mtime_ns INTEGER NOT NULL, model TEXT,
			summary TEXT NOT NULL, created_at INTEGER NOT NULL,
			PRIMARY KEY(source, session_id));`,
		// One row per session — the listing registry, separate from the chunk
		// search index. Populated from disk (open-only-changed; mtime_ns+size are
		// the cache key) so `recall list` reflects new sessions without a reindex
		// and without re-opening unchanged files. The chunks table is now only a
		// search artifact.
		`CREATE TABLE IF NOT EXISTS sessions (
			path TEXT PRIMARY KEY, source TEXT NOT NULL, session_id TEXT NOT NULL,
			project TEXT, title TEXT,
			first_ts INTEGER, last_ts INTEGER, msg_count INTEGER, mode TEXT,
			mtime_ns INTEGER NOT NULL, size INTEGER NOT NULL,
			title_version INTEGER NOT NULL DEFAULT 0);`,
		`CREATE INDEX IF NOT EXISTS idx_sessions_sid ON sessions(source, session_id);`,
		`CREATE INDEX IF NOT EXISTS idx_sessions_last ON sessions(last_ts);`,
		`CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='id');`,
		`CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
			INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;`,
		`CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
			INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', old.id, old.text); END;`,
	}
	for _, q := range stmts {
		if _, err := s.db.Exec(q); err != nil {
			return fmt.Errorf("init: %w (%.60s)", err, q)
		}
	}
	return s.migrate()
}

// migrate upgrades a pre-existing DB in place: adds the embed_model columns if
// they are missing and backfills them from the legacy global meta.embed_model
// (the single model the whole index was built with before per-row tracking).
func (s *Store) migrate() error {
	for _, c := range []struct{ table, col string }{
		{"files", "embed_model"},
		{"chunks", "embed_model"},
	} {
		if err := s.ensureColumn(c.table, c.col, "TEXT"); err != nil {
			return err
		}
		// Backfill rows that predate the column from the old global value.
		if _, err := s.db.Exec(`UPDATE ` + c.table + ` SET embed_model=
			(SELECT value FROM meta WHERE key='embed_model')
			WHERE embed_model IS NULL
			  AND EXISTS(SELECT 1 FROM meta WHERE key='embed_model')`); err != nil {
			return fmt.Errorf("backfill %s.%s: %w", c.table, c.col, err)
		}
	}
	// files.cursor is where the last parse of the file stopped (an opaque JSON
	// blob owned by internal/index), so a grown transcript embeds only its new
	// tail. NULL just means the next change re-reads the file from the start.
	for _, c := range []struct{ table, col, decl string }{
		{"files", "cursor", "TEXT"},
		{"index_runs", "text_completed_at", "INTEGER"},
		{"index_runs", "pending_chunks", "INTEGER NOT NULL DEFAULT 0"},
		{"index_runs", "embed_error", "TEXT NOT NULL DEFAULT ''"},
		{"sessions", "title_version", "INTEGER NOT NULL DEFAULT 0"},
	} {
		if err := s.ensureColumn(c.table, c.col, c.decl); err != nil {
			return err
		}
	}
	// Indexes guaranteed to exist on both fresh and migrated DBs.
	for _, q := range []string{
		`CREATE INDEX IF NOT EXISTS idx_chunks_model ON chunks(embed_model)`,
		`CREATE INDEX IF NOT EXISTS idx_sessions_session_id ON sessions(session_id)`,
		`CREATE INDEX IF NOT EXISTS idx_summaries_session_id ON summaries(session_id)`,
	} {
		if _, err := s.db.Exec(q); err != nil {
			return err
		}
	}
	return nil
}

// ensureColumn adds a column to a table if it is not already present.
func (s *Store) ensureColumn(table, col, decl string) error {
	hasColumn := func() (bool, error) {
		var exists bool
		err := s.db.QueryRow(`SELECT EXISTS(SELECT 1 FROM pragma_table_info(?) WHERE name=?)`,
			table, col).Scan(&exists)
		return exists, err
	}
	if exists, err := hasColumn(); err != nil || exists {
		return err
	}
	_, err := s.db.Exec(`ALTER TABLE ` + table + ` ADD COLUMN ` + col + ` ` + decl)
	if err != nil {
		// Another process opening the same old DB may have added it first.
		if exists, _ := hasColumn(); exists {
			return nil
		}
	}
	return err
}

// --- meta -------------------------------------------------------------------

func (s *Store) GetMeta(key string) (string, error) {
	var v string
	err := s.db.QueryRow(`SELECT value FROM meta WHERE key=?`, key).Scan(&v)
	if err == sql.ErrNoRows {
		return "", nil
	}
	return v, err
}

func (s *Store) SetMeta(key, value string) error {
	_, err := s.db.Exec(`INSERT INTO meta(key,value) VALUES(?,?)
		ON CONFLICT(key) DO UPDATE SET value=excluded.value`, key, value)
	return err
}

// --- manifest ---------------------------------------------------------------

type FileMeta struct {
	Source     string
	MtimeNs    int64
	Size       int64
	IndexedAt  int64
	EmbedModel string
	Cursor     string // JSON owned by internal/index; "" if never recorded
	Chunks     int    // chunks currently stored for the file
}

func (s *Store) Manifest() (map[string]FileMeta, error) {
	rows, err := s.db.Query(`SELECT path, source, mtime_ns, size, indexed_at, COALESCE(embed_model,''), COALESCE(cursor,''),
		(SELECT COUNT(*) FROM chunks WHERE file_path=files.path) FROM files`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	m := map[string]FileMeta{}
	for rows.Next() {
		var p string
		var fm FileMeta
		if err := rows.Scan(&p, &fm.Source, &fm.MtimeNs, &fm.Size, &fm.IndexedAt, &fm.EmbedModel, &fm.Cursor, &fm.Chunks); err != nil {
			return nil, err
		}
		m[p] = fm
	}
	return m, rows.Err()
}

// --- writes -----------------------------------------------------------------

type Chunk struct {
	Source, SessionID, Project, Title, Role, Text string
	Ts                                            int64
	Embedding                                     []float32
}

// FileUpdate is one file's new manifest row plus the chunks to insert for it.
type FileUpdate struct {
	Path, Source, EmbedModel string
	MtimeNs, Size, IndexedAt int64
	Cursor                   string
	Chunks                   []Chunk
}

// ReplaceFile atomically swaps all chunks for a file and updates its manifest.
// For an already indexed file, reuse vectors that match text and model exactly.
func (s *Store) ReplaceFile(u FileUpdate, indexed bool) error {
	return s.writeFile(u, indexed, func(tx *sql.Tx) error {
		_, err := tx.Exec(`DELETE FROM chunks WHERE file_path=?`, u.Path)
		return err
	})
}

// ErrStale means a file's manifest row changed after it was read, so chunks
// computed from that reading must not be applied.
var ErrStale = errors.New("file was re-indexed concurrently")

// AppendFile atomically adds the chunks for text appended to an indexed file,
// keeping the chunks it already has, and updates its manifest row. A non-empty
// retitle also renames the file's existing chunks, for when the appended part
// retitled the session. prev is the row the append was computed from; if the
// row has changed since (another recall, possibly one that predates cursors,
// re-indexed the file meanwhile), nothing is written and ErrStale is returned.
func (s *Store) AppendFile(u FileUpdate, prev FileMeta, retitle string) error {
	return s.writeFile(u, true, func(tx *sql.Tx) error {
		var n int
		// The chunk count matters because a build that predates cursors can
		// rewrite every other column to the same values (same second, same
		// stat) while having indexed more of the file.
		if err := tx.QueryRow(`SELECT COUNT(*) FROM files WHERE path=? AND mtime_ns=? AND size=?
			AND indexed_at=? AND COALESCE(embed_model,'')=? AND COALESCE(cursor,'')=?
			AND (SELECT COUNT(*) FROM chunks WHERE file_path=?)=?`,
			u.Path, prev.MtimeNs, prev.Size, prev.IndexedAt, prev.EmbedModel, prev.Cursor,
			u.Path, prev.Chunks).Scan(&n); err != nil {
			return err
		}
		if n == 0 {
			return ErrStale
		}
		if retitle == "" {
			return nil
		}
		_, err := tx.Exec(`UPDATE chunks SET title=? WHERE file_path=?`, retitle, u.Path)
		return err
	})
}

// writeFile runs prepare, inserts u.Chunks and upserts the manifest row in one
// transaction.
func (s *Store) writeFile(u FileUpdate, reuse bool, prepare func(*sql.Tx) error) error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()

	var vectors map[string][]byte
	if reuse {
		vectors, err = reusableVectors(tx, u)
		if err != nil {
			return err
		}
	}
	if err := prepare(tx); err != nil {
		return err
	}
	stmt, err := tx.Prepare(`INSERT INTO chunks
		(file_path, source, session_id, project, title, ts, role, text, embedding, embed_model)
		VALUES(?,?,?,?,?,?,?,?,?,?)`)
	if err != nil {
		return err
	}
	defer stmt.Close()
	for _, c := range u.Chunks {
		vector, model := vectors[c.Text], ""
		if len(c.Embedding) != 0 {
			vector = encodeVec(c.Embedding)
		}
		if len(vector) != 0 {
			model = u.EmbedModel
		}
		if _, err := stmt.Exec(u.Path, c.Source, c.SessionID, c.Project, c.Title,
			c.Ts, c.Role, c.Text, vector, model); err != nil {
			return err
		}
	}
	var fileModel string
	if err := tx.QueryRow(`SELECT CASE WHEN COUNT(*)=0 THEN ?
		WHEN MIN(COALESCE(embed_model,'')) = MAX(COALESCE(embed_model,''))
		THEN MIN(COALESCE(embed_model,'')) ELSE '' END FROM chunks WHERE file_path=?`,
		u.EmbedModel, u.Path).Scan(&fileModel); err != nil {
		return err
	}
	if _, err := tx.Exec(`INSERT INTO files(path, source, mtime_ns, size, indexed_at, embed_model, cursor)
		VALUES(?,?,?,?,?,?,?)
		ON CONFLICT(path) DO UPDATE SET
			source=excluded.source, mtime_ns=excluded.mtime_ns,
			size=excluded.size, indexed_at=excluded.indexed_at,
			embed_model=excluded.embed_model, cursor=excluded.cursor`,
		u.Path, u.Source, u.MtimeNs, u.Size, u.IndexedAt, fileModel, u.Cursor); err != nil {
		return err
	}
	return tx.Commit()
}

// Use the file index even when SQLite estimates the model index is cheaper.
// Hex keeps embedded NULs intact through SQLite's JSON membership test. The
// incoming texts are one parameter so large transcripts fit SQLite's bind limit.
const reusableVectorsSQL = `SELECT text, embedding FROM chunks INDEXED BY idx_chunks_file
	WHERE file_path=? AND embed_model=? AND length(embedding)>0
	AND hex(text) IN (SELECT upper(value) FROM json_each(?))`

func reusableVectors(tx *sql.Tx, u FileUpdate) (map[string][]byte, error) {
	var texts []string
	for _, c := range u.Chunks {
		if len(c.Embedding) == 0 {
			texts = append(texts, hex.EncodeToString([]byte(c.Text)))
		}
	}
	if len(texts) == 0 {
		return nil, nil
	}
	incoming, err := json.Marshal(texts)
	if err != nil {
		return nil, err
	}
	rows, err := tx.Query(reusableVectorsSQL, u.Path, u.EmbedModel, string(incoming))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	vectors := map[string][]byte{}
	for rows.Next() {
		var text string
		var vector []byte
		if err := rows.Scan(&text, &vector); err != nil {
			return nil, err
		}
		vectors[text] = vector
	}
	return vectors, rows.Err()
}

func (s *Store) DeleteFile(path string) error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err := tx.Exec(`DELETE FROM chunks WHERE file_path=?`, path); err != nil {
		return err
	}
	if _, err := tx.Exec(`DELETE FROM files WHERE path=?`, path); err != nil {
		return err
	}
	return tx.Commit()
}

// --- reads ------------------------------------------------------------------

// SessionRef identifies one session in a specific source.
type SessionRef struct {
	Source    string
	SessionID string
}

// Filter narrows the candidate set before ranking.
type Filter struct {
	Source  string
	Project string
	Since   int64
	// ExcludeExec drops non-interactive `codex exec`/headless/subagent sessions.
	// It is not a chunks column, so the search layer enforces it at
	// session-collapse time (via sessions.mode with an adapter.Mode fallback).
	ExcludeExec bool
	// ExcludeSessions removes calling agent sessions (Claude/Codex/Agy) before ranking.
	ExcludeSessions []SessionRef
}

func likeContains(s string) string {
	s = strings.ReplaceAll(s, `\`, `\\`)
	s = strings.ReplaceAll(s, `%`, `\%`)
	s = strings.ReplaceAll(s, `_`, `\_`)
	return "%" + s + "%"
}

func (f Filter) where(prefix string) (string, []any) {
	q := ""
	var args []any
	if f.Source != "" {
		q += " AND " + prefix + "source=?"
		args = append(args, f.Source)
	}
	if f.Project != "" {
		q += " AND " + prefix + "project LIKE ? ESCAPE '\\'"
		args = append(args, likeContains(f.Project))
	}
	if f.Since > 0 {
		q += " AND " + prefix + "ts>=?"
		args = append(args, f.Since)
	}
	for _, ex := range f.ExcludeSessions {
		if ex.Source != "" && ex.SessionID != "" {
			q += " AND NOT (" + prefix + "source=? AND " + prefix + "session_id IS ?)"
			args = append(args, ex.Source, ex.SessionID)
		}
	}
	return q, args
}

type Row struct {
	ID                                            int64
	Source, SessionID, Project, Title, Role, Text string
	Path                                          string // transcript file on disk
	Ts                                            int64
	Embedding                                     []float32
}

// Candidates returns rows with usable embeddings matching the filter (for cosine).
// When embedModel is non-empty, only chunks embedded with that model are
// returned — vectors from other models live in a different space and must not
// be compared against the query vector.
func (s *Store) Candidates(f Filter, embedModel string) ([]Row, error) {
	where, args := f.where("")
	if embedModel != "" {
		where += " AND embed_model=?"
		args = append(args, embedModel)
	}
	rows, err := s.db.Query(`SELECT id, source, session_id, project, title, ts, role, text, file_path, embedding
		FROM chunks WHERE length(embedding)>0`+where, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Row
	for rows.Next() {
		var r Row
		var emb []byte
		if err := rows.Scan(&r.ID, &r.Source, &r.SessionID, &r.Project, &r.Title,
			&r.Ts, &r.Role, &r.Text, &r.Path, &emb); err != nil {
			return nil, err
		}
		r.Embedding = decodeVec(emb)
		out = append(out, r)
	}
	return out, rows.Err()
}

// Lexical returns rows matching an FTS5 query, best (lowest bm25) first.
func (s *Store) Lexical(match string, f Filter, limit int) ([]Row, error) {
	where, args := f.where("c.")
	all := append([]any{match}, args...)
	q := `SELECT c.id, c.source, c.session_id, c.project, c.title, c.ts, c.role, c.text, c.file_path
		FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid
		WHERE chunks_fts MATCH ?` + where + `
		ORDER BY bm25(chunks_fts) LIMIT ?`
	all = append(all, limit)
	rows, err := s.db.Query(q, all...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Row
	for rows.Next() {
		var r Row
		if err := rows.Scan(&r.ID, &r.Source, &r.SessionID, &r.Project, &r.Title,
			&r.Ts, &r.Role, &r.Text, &r.Path); err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

// SessHit is the best-matching chunk for one path under a single FTS term.
type SessHit struct {
	Row   Row
	Score float64 // -bm25, so higher is a better match
}

// SessionHits maps session keys ("source\x00session_id") to their best hit at
// each path. Keep duplicate paths until the search can check which ones are live.
type SessionHits map[string]map[string]SessHit

func (s *Store) SessionsMatching(match string, f Filter) (SessionHits, error) {
	where, args := f.where("c.")
	all := append([]any{match}, args...)
	q := `SELECT c.id, c.source, c.session_id, c.project, c.title, c.ts, c.role, c.text, c.file_path, bm25(chunks_fts) AS b
		FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid
		WHERE chunks_fts MATCH ?` + where
	rows, err := s.db.Query(q, all...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make(SessionHits)
	for rows.Next() {
		var r Row
		var b float64
		if err := rows.Scan(&r.ID, &r.Source, &r.SessionID, &r.Project, &r.Title,
			&r.Ts, &r.Role, &r.Text, &r.Path, &b); err != nil {
			return nil, err
		}
		key := r.Source + "\x00" + r.SessionID
		paths := out[key]
		if paths == nil {
			paths = make(map[string]SessHit)
			out[key] = paths
		}
		hit := SessHit{Row: r, Score: -b}
		if prev, ok := paths[r.Path]; !ok || hit.BetterThan(prev) {
			paths[r.Path] = hit
		}
	}
	return out, rows.Err()
}

func (h SessHit) BetterThan(other SessHit) bool {
	return h.Score > other.Score || (h.Score == other.Score && h.Row.ID < other.Row.ID)
}

func (s *Store) Counts() (files, chunks int, err error) {
	if err = s.db.QueryRow(`SELECT COUNT(*) FROM files`).Scan(&files); err != nil {
		return 0, 0, err
	}
	err = s.db.QueryRow(`SELECT COUNT(*) FROM chunks`).Scan(&chunks)
	return
}

// --- query log --------------------------------------------------------------

// QueryLog is one recorded search. TopSessions holds "source/session_id"
// strings, best match first.
type QueryLog struct {
	Ts          int64    `json:"ts"`
	Query       string   `json:"query"`
	Mode        string   `json:"mode"`
	Source      string   `json:"source,omitempty"`
	Project     string   `json:"project,omitempty"`
	Since       int64    `json:"since,omitempty"`
	Limit       int      `json:"limit"`
	Model       string   `json:"model,omitempty"`
	NResults    int      `json:"n_results"`
	TopSessions []string `json:"top_sessions,omitempty"`
	DurationMs  int64    `json:"duration_ms"`
}

// LogQuery records one search. Called best-effort; a logging error must never
// fail the search, so callers should only warn on the returned error.
func (s *Store) LogQuery(q QueryLog) error {
	topSessions := q.TopSessions
	if topSessions == nil {
		topSessions = []string{}
	}
	top, _ := json.Marshal(topSessions)
	_, err := s.db.Exec(`INSERT INTO queries
		(ts, query, mode, source, project, since, lim, model, n_results, top_sessions, duration_ms)
		VALUES(?,?,?,?,?,?,?,?,?,?,?)`,
		q.Ts, q.Query, q.Mode, q.Source, q.Project, q.Since, q.Limit, q.Model,
		q.NResults, string(top), q.DurationMs)
	return err
}

// RecentQueries returns the most recent logged searches, newest first.
func (s *Store) RecentQueries(limit int) ([]QueryLog, error) {
	rows, err := s.db.Query(`SELECT ts, query, mode, COALESCE(source,''), COALESCE(project,''),
		COALESCE(since,0), COALESCE(lim,0), COALESCE(model,''), n_results,
		COALESCE(top_sessions,''), COALESCE(duration_ms,0)
		FROM queries ORDER BY ts DESC, id DESC LIMIT ?`, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []QueryLog{}
	for rows.Next() {
		var q QueryLog
		var top string
		if err := rows.Scan(&q.Ts, &q.Query, &q.Mode, &q.Source, &q.Project, &q.Since,
			&q.Limit, &q.Model, &q.NResults, &top, &q.DurationMs); err != nil {
			return nil, err
		}
		if top != "" {
			_ = json.Unmarshal([]byte(top), &q.TopSessions)
		}
		out = append(out, q)
	}
	return out, rows.Err()
}

// ModelCounts reports how many files are indexed under each embedding model —
// the answer to "how is the data currently indexed?".
func (s *Store) ModelCounts() (map[string]int, error) {
	rows, err := s.db.Query(`SELECT COALESCE(NULLIF(embed_model,''),'(unknown)'), COUNT(*)
		FROM files GROUP BY 1 ORDER BY 2 DESC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]int{}
	for rows.Next() {
		var m string
		var n int
		if err := rows.Scan(&m, &n); err != nil {
			return nil, err
		}
		out[m] = n
	}
	return out, rows.Err()
}

// FilesNotOnModel counts files that lack a complete set of vectors for model.
func (s *Store) FilesNotOnModel(model string) (int, error) {
	var n int
	err := s.db.QueryRow(`SELECT COUNT(*) FROM files WHERE COALESCE(embed_model,'') <> ?`, model).Scan(&n)
	return n, err
}

// --- vector codec -----------------------------------------------------------

func encodeVec(v []float32) []byte {
	b := make([]byte, len(v)*4)
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(f))
	}
	return b
}

func decodeVec(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return v
}
