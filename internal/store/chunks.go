package store

import (
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"strings"
)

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
	// ReuseFromPath optionally names a previous path for the same logical
	// rollout (e.g. a plain .jsonl replaced by .jsonl.zst) whose same-model
	// vectors should be reused when indexing Path.
	ReuseFromPath            string
	MtimeNs, Size, IndexedAt int64
	Cursor                   string
	Chunks                   []Chunk
}

// ReplaceFile atomically swaps all chunks for a file and updates its manifest.
// For an already indexed file (or a replacement carrying ReuseFromPath), reuse
// vectors that match text and model exactly.
func (s *Store) ReplaceFile(u FileUpdate, indexed bool) error {
	return s.writeFile(u, indexed || u.ReuseFromPath != "", func(tx *sql.Tx) error {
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
	sourcePath := u.ReuseFromPath
	if sourcePath == "" {
		sourcePath = u.Path
	}
	rows, err := tx.Query(reusableVectorsSQL, sourcePath, u.EmbedModel, string(incoming))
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
