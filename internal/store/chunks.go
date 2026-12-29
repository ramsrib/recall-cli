package store

import (
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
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
	Path, Source, EmbedModel, Mode string
	// ReuseFromPath optionally names a previous path for the same logical
	// rollout (e.g. a plain .jsonl replaced by .jsonl.zst) whose vectors should
	// be reused when indexing Path.
	ReuseFromPath            string
	MtimeNs, Size, IndexedAt int64
	Cursor                   string
	Chunks                   []Chunk
}

// ReplaceFile atomically swaps all chunks for a file and updates its manifest.
// For an already indexed file (or a replacement carrying ReuseFromPath), reuse
// vectors that match the text exactly. Each keeps the model that made it.
//
// A chunk holds one vector, so after an interrupted model switch the copies of
// a repeated text can be the only place each model's vector is kept. Every
// model with a vector for a text therefore gets one of its new copies,
// u.EmbedModel first, and any further copies repeat the first vector.
func (s *Store) ReplaceFile(u FileUpdate, indexed bool) error {
	reuse := noReuse
	if indexed || u.ReuseFromPath != "" {
		reuse = reuseEachModel
	}
	return s.writeFile(u, reuse, func(tx *sql.Tx) error {
		_, err := tx.Exec(`DELETE FROM chunks WHERE file_path=?`, u.Path)
		return err
	})
}

// ErrStale means a file's manifest row changed after it was read, so chunks
// computed from that reading must not be applied.
var ErrStale = errors.New("file was re-indexed concurrently")

// AppendFile atomically adds the chunks for text appended to an indexed file,
// keeping the chunks it already has, and updates its manifest row. The kept
// chunks still hold every model's vector, so repeated text reuses just one,
// u.EmbedModel's if there is one. A non-empty retitle also renames the file's
// existing chunks, for when the appended part retitled the session. prev is the
// row the append was computed from; if the row has changed since (another
// recall, possibly one that predates cursors, re-indexed the file meanwhile),
// nothing is written and ErrStale is returned.
func (s *Store) AppendFile(u FileUpdate, prev FileMeta, retitle string) error {
	return s.writeFile(u, reuseFirst, func(tx *sql.Tx) error {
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

func normalizeMode(mode string) string {
	if mode == "" {
		return "interactive"
	}
	return mode
}

type vectorReuse int

const (
	noReuse        vectorReuse = iota
	reuseFirst                 // every copy of a text takes its first reusable vector
	reuseEachModel             // copies take one vector per model, then the first again
)

// writeFile runs prepare, inserts u.Chunks and upserts the manifest row in one
// transaction.
func (s *Store) writeFile(u FileUpdate, reuse vectorReuse, prepare func(*sql.Tx) error) error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()

	var vectors map[string][]storedVector
	if reuse != noReuse {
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
	copies := map[string]int{}
	for _, c := range u.Chunks {
		var v storedVector
		if len(c.Embedding) != 0 {
			v = storedVector{encodeVec(c.Embedding), u.EmbedModel}
		} else if stored := vectors[c.Text]; len(stored) > 0 {
			v = stored[0]
			if n := copies[c.Text]; reuse == reuseEachModel && n < len(stored) {
				v = stored[n]
			}
			copies[c.Text]++
		}
		if _, err := stmt.Exec(u.Path, c.Source, c.SessionID, c.Project, c.Title,
			c.Ts, c.Role, c.Text, v.embedding, v.model); err != nil {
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
	if _, err := tx.Exec(`INSERT INTO files(path, source, mtime_ns, size, indexed_at, embed_model, cursor, mode)
		VALUES(?,?,?,?,?,?,?,?)
		ON CONFLICT(path) DO UPDATE SET
			source=excluded.source, mtime_ns=excluded.mtime_ns,
			size=excluded.size, indexed_at=excluded.indexed_at,
			embed_model=excluded.embed_model, cursor=excluded.cursor, mode=excluded.mode`,
		u.Path, u.Source, u.MtimeNs, u.Size, u.IndexedAt, fileModel, u.Cursor, normalizeMode(u.Mode)); err != nil {
		return err
	}
	return tx.Commit()
}

// Use the file index even when SQLite estimates the model index is cheaper.
// Hex keeps embedded NULs intact through SQLite's JSON membership test. The
// incoming texts are one parameter so large transcripts fit SQLite's bind limit.
const reusableVectorsSQL = `SELECT text, embedding, embed_model FROM chunks INDEXED BY idx_chunks_file
	WHERE file_path=? AND embed_model<>'' AND length(embedding)>0
	AND hex(text) IN (SELECT upper(value) FROM json_each(?)) ORDER BY id`

type storedVector struct {
	embedding []byte
	model     string
}

// reusableVectors finds the file's vectors for the incoming texts, one per model
// that has one: u.EmbedModel's first, then the others in file order.
func reusableVectors(tx *sql.Tx, u FileUpdate) (map[string][]storedVector, error) {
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
	rows, err := tx.Query(reusableVectorsSQL, sourcePath, string(incoming))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	vectors := map[string][]storedVector{}
	for rows.Next() {
		var text string
		var v storedVector
		if err := rows.Scan(&text, &v.embedding, &v.model); err != nil {
			return nil, err
		}
		stored := vectors[text]
		if slices.ContainsFunc(stored, func(o storedVector) bool { return o.model == v.model }) {
			continue
		}
		if v.model == u.EmbedModel {
			vectors[text] = slices.Insert(stored, 0, v)
		} else {
			vectors[text] = append(stored, v)
		}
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
	// ExcludeExec drops non-interactive `codex exec`/headless/subagent sessions before ranking.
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

// where filters chunks (c) joined with their files (f). Since selects sessions
// by the registry's last_ts, as ListSessions and the summary search do, so an
// older message counts when its transcript was active later. No message is newer
// than its session's last_ts. The message times are for memory notes, which have
// no registry row, and for rows that an older version wrote, whose last_ts is the
// file's modification time until the registry is refreshed.
func (f Filter) where() (string, []any) {
	return f.whereOn("c", fmt.Sprintf(`c.file_path IN (SELECT path FROM sessions WHERE last_ts>=? AND title_version>=%d
		UNION SELECT file_path FROM chunks WHERE ts>=?)`, sessionTitleVersion), "f.mode")
}

// whereOn builds the conditions for rows whose source, project and session_id
// are in table, with the given mode expression and since condition, whose every
// placeholder is the cutoff.
func (f Filter) whereOn(table, since, mode string) (string, []any) {
	q := ""
	var args []any
	if f.Source != "" {
		q += " AND " + table + ".source=?"
		args = append(args, f.Source)
	}
	if f.Project != "" {
		q += " AND " + table + ".project LIKE ? ESCAPE '\\'"
		args = append(args, likeContains(f.Project))
	}
	if f.Since > 0 {
		q += " AND " + since
		for range strings.Count(since, "?") {
			args = append(args, f.Since)
		}
	}
	if f.ExcludeExec {
		q += " AND " + mode + " <> 'exec'"
	}
	for _, ex := range f.ExcludeSessions {
		if ex.Source != "" && ex.SessionID != "" {
			q += " AND NOT (" + table + ".source=? AND " + table + ".session_id IS ?)"
			args = append(args, ex.Source, ex.SessionID)
		}
	}
	return q, args
}

type Row struct {
	ID                                                  int64 // chunk ID, or negative for a summary
	Source, SessionID, Project, Title, Role, Text, Mode string
	Path                                                string // transcript file on disk
	Ts                                                  int64
	Embedding                                           []float32
	LexScore                                            float64 // -bm25 from a full-text search, so higher is a better match
}

// ftsScore weights a match in the title 3x and in the project 2x. It negates
// bm25, which SQLite returns as lower-is-better.
const ftsScore = `-bm25(chunks_fts, 3.0, 2.0, 1.0)`

// Candidates returns rows with usable embeddings matching the filter (for cosine).
// When embedModel is non-empty, only chunks embedded with that model are
// returned — vectors from other models live in a different space and must not
// be compared against the query vector.
func (s *Store) Candidates(f Filter, embedModel string) ([]Row, error) {
	where, args := f.where()
	if embedModel != "" {
		where += " AND (c.embed_model=? OR (c.embed_model IS NULL AND f.embed_model=?))"
		args = append(args, embedModel, embedModel)
	}
	rows, err := s.db.Query(`SELECT c.id, c.source, c.session_id, c.project, c.title, c.ts, c.role, c.text, c.file_path, f.mode, c.embedding
		FROM chunks c JOIN files f ON f.path=c.file_path WHERE length(c.embedding)>0`+where, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Row
	for rows.Next() {
		var r Row
		var emb []byte
		if err := rows.Scan(&r.ID, &r.Source, &r.SessionID, &r.Project, &r.Title,
			&r.Ts, &r.Role, &r.Text, &r.Path, &r.Mode, &emb); err != nil {
			return nil, err
		}
		r.Embedding = decodeVec(emb)
		out = append(out, r)
	}
	return out, rows.Err()
}

// Lexical returns rows matching an FTS5 query, best LexScore first. Ties go to
// the newest row, as in the final ranking, so the limit can't cut it off.
func (s *Store) Lexical(match string, f Filter, limit int) ([]Row, error) {
	where, args := f.where()
	all := append([]any{match}, args...)
	q := `SELECT c.id, c.source, c.session_id, c.project, c.title, c.ts, c.role, c.text, c.file_path, f.mode, ` + ftsScore + ` AS score
		FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid
		JOIN files f ON f.path=c.file_path
		WHERE chunks_fts MATCH ?` + where + `
		ORDER BY score DESC, COALESCE(c.ts,0) DESC, c.id LIMIT ?`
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
			&r.Ts, &r.Role, &r.Text, &r.Path, &r.Mode, &r.LexScore); err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

// SessHit is the best-matching chunk or summary for one path under a single FTS term.
type SessHit struct {
	Row   Row
	Score float64 // -bm25, so higher is a better match
}

// SessionHits maps session keys ("source\x00session_id") to their best hit at
// each path. Keep duplicate paths until the search can check which ones are live.
type SessionHits map[string]map[string]SessHit

func (s *Store) SessionsMatching(match string, f Filter) (SessionHits, error) {
	where, args := f.where()
	all := append([]any{match}, args...)
	q := `SELECT c.id, c.source, c.session_id, c.project, c.title, c.ts, c.role, c.text, c.file_path, f.mode, ` + ftsScore + `
		FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid
		JOIN files f ON f.path=c.file_path
		WHERE chunks_fts MATCH ?` + where
	rows, err := s.db.Query(q, all...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make(SessionHits)
	for rows.Next() {
		var r Row
		if err := rows.Scan(&r.ID, &r.Source, &r.SessionID, &r.Project, &r.Title,
			&r.Ts, &r.Role, &r.Text, &r.Path, &r.Mode, &r.LexScore); err != nil {
			return nil, err
		}
		out.add(SessHit{Row: r, Score: r.LexScore})
	}
	return out, rows.Err()
}

// add keeps hit if it is the best one so far for its session and path.
func (h SessionHits) add(hit SessHit) {
	key := hit.Row.Source + "\x00" + hit.Row.SessionID
	paths := h[key]
	if paths == nil {
		paths = make(map[string]SessHit)
		h[key] = paths
	}
	if prev, ok := paths[hit.Row.Path]; !ok || hit.BetterThan(prev) {
		paths[hit.Row.Path] = hit
	}
}

// Merge adds every hit in other to h.
func (h SessionHits) Merge(other SessionHits) {
	for _, paths := range other {
		for _, hit := range paths {
			h.add(hit)
		}
	}
}

// eachSummary calls visit for every summary matching an FTS5 query, best first,
// until it returns false. A session with several transcripts is visited once
// for each, newest first. It visits nothing if the index isn't built yet.
func (s *Store) eachSummary(match string, f Filter, visit func(Row) bool) error {
	if ready, err := summariesFTSReady(s.db); err != nil || !ready {
		return err
	}
	where, args := f.whereOn("s", fmt.Sprintf(`((s.last_ts>=? AND s.title_version>=%d)
		OR EXISTS (SELECT 1 FROM chunks WHERE file_path=s.path AND ts>=?))`, sessionTitleVersion), "COALESCE(s.mode,'')")
	// Negative IDs can't collide with chunk IDs. Summaries are curated
	// overviews, so they score a little above a chunk matching equally well.
	rows, err := s.db.Query(`SELECT -sm.rowid, s.source, s.session_id, COALESCE(s.project,''), COALESCE(s.title,''),
			COALESCE(s.last_ts,0), 'summary', sm.summary, s.path, COALESCE(s.mode,''), -bm25(summaries_fts) * 1.35 AS score
		FROM summaries_fts JOIN summaries sm ON sm.rowid = summaries_fts.rowid
		JOIN sessions s ON s.source = sm.source AND s.session_id = sm.session_id
		WHERE summaries_fts MATCH ?`+where+`
		ORDER BY score DESC, s.last_ts DESC, s.path`, append([]any{match}, args...)...)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var r Row
		if err := rows.Scan(&r.ID, &r.Source, &r.SessionID, &r.Project, &r.Title,
			&r.Ts, &r.Role, &r.Text, &r.Path, &r.Mode, &r.LexScore); err != nil {
			return err
		}
		if !visit(r) {
			break
		}
	}
	return rows.Err()
}

// LexicalSummaries returns up to limit rows for the cached summaries matching
// an FTS5 query, best LexScore first. A session with several transcripts has a
// row for each, all with the summary's ID, so the search can pick a live one.
func (s *Store) LexicalSummaries(match string, f Filter, limit int) ([]Row, error) {
	if limit <= 0 {
		return nil, nil
	}
	var out []Row
	err := s.eachSummary(match, f, func(r Row) bool {
		out = append(out, r)
		return len(out) < limit
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// SummarySessionsMatching is SessionsMatching for cached summaries.
func (s *Store) SummarySessionsMatching(match string, f Filter) (SessionHits, error) {
	out := make(SessionHits)
	err := s.eachSummary(match, f, func(r Row) bool {
		out.add(SessHit{Row: r, Score: r.LexScore})
		return true
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// BetterThan orders hits fully, so map order never decides. Only copies of one
// summary share an ID, and the newest wins.
func (h SessHit) BetterThan(other SessHit) bool {
	if h.Score != other.Score {
		return h.Score > other.Score
	}
	if h.Row.ID != other.Row.ID {
		return h.Row.ID < other.Row.ID
	}
	if h.Row.Ts != other.Row.Ts {
		return h.Row.Ts > other.Row.Ts
	}
	return h.Row.Path < other.Row.Path
}
