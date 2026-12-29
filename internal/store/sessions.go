package store

import (
	"database/sql"
	"strings"
)

// SessionMeta is one row in the session list, read from the sessions registry
// (one row per session file) joined with pin and summary state. It backs
// `recall list` — and, through it, any GUI client's session list. It no longer
// aggregates the chunk search index, so listing sessions never needs a reindex.
type SessionMeta struct {
	Source     string `json:"source"`
	SessionID  string `json:"session_id"`
	Project    string `json:"project"`
	Title      string `json:"title"`
	FirstTs    int64  `json:"first_ts"`
	LastTs     int64  `json:"last_ts"`
	MsgCount   int    `json:"msg_count"`
	Path       string `json:"path"`
	Pinned     bool   `json:"pinned"`
	PinnedAt   int64  `json:"pinned_at,omitempty"`
	HasSummary bool   `json:"has_summary"`
	Archived   bool   `json:"archived"`
	// Mode is "interactive" (a human-driven TUI/desktop session) or "exec" (a
	// non-interactive, programmatic run — `codex exec`, `claude -p`/SDK).
	Mode string `json:"mode"`
}

// SessionRow is a persisted registry row (one per session file). mtime_ns +
// size are the cache key the refresh pass uses to skip unchanged files.
type SessionRow struct {
	Path, Source, SessionID, Project, Title, Mode string
	FirstTs, LastTs                               int64
	MsgCount                                      int
	MtimeNs, Size                                 int64
}

// SessionStamp is a snapshot of a registry row's source and cache key.
type SessionStamp struct {
	Source       string
	mtimeNs      int64
	size         int64
	titleVersion int
}

// Old cache rows are refreshed once to pick up updated title, Codex fork ID,
// subagent mode classification, and transcript-cleaning rules.
// Version 3 added the transcript cleaner. Version 4 takes last_ts from the last
// recorded event instead of the file's modification time.
const sessionTitleVersion = 4

// Size is the size the row was read with.
func (s SessionStamp) Size() int64 { return s.size }

func (s SessionStamp) Matches(mtimeNs, size int64) bool {
	return s.mtimeNs == mtimeNs && s.size == size && s.titleVersion == sessionTitleVersion
}

// SessionsManifest returns the cached fingerprint of every known session file,
// so the refresh pass can stat-and-skip files that haven't changed.
func (s *Store) SessionsManifest() (map[string]SessionStamp, error) {
	rows, err := s.db.Query(`SELECT path, source, mtime_ns, size, title_version FROM sessions`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]SessionStamp{}
	for rows.Next() {
		var p string
		var st SessionStamp
		if err := rows.Scan(&p, &st.Source, &st.mtimeNs, &st.size, &st.titleVersion); err != nil {
			return nil, err
		}
		out[p] = st
	}
	return out, rows.Err()
}

// UpsertSession writes (or replaces) one session's registry row.
func (s *Store) UpsertSession(r SessionRow) error {
	_, err := s.db.Exec(`INSERT INTO sessions
		(path, source, session_id, project, title, first_ts, last_ts, msg_count, mode, mtime_ns, size, title_version)
	VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
		ON CONFLICT(path) DO UPDATE SET
			source=excluded.source, session_id=excluded.session_id,
			project=excluded.project, title=excluded.title,
			first_ts=excluded.first_ts, last_ts=excluded.last_ts,
			msg_count=excluded.msg_count, mode=excluded.mode,
			mtime_ns=excluded.mtime_ns, size=excluded.size, title_version=excluded.title_version`,
		r.Path, r.Source, r.SessionID, r.Project, r.Title,
		r.FirstTs, r.LastTs, r.MsgCount, r.Mode, r.MtimeNs, r.Size, sessionTitleVersion)
	return err
}

// SessionTitle returns the title from a registry row using the current rules.
func (s *Store) SessionTitle(path string) (title string, ok bool) {
	err := s.db.QueryRow(`SELECT COALESCE(title,'') FROM sessions WHERE path=? AND title_version=?`,
		path, sessionTitleVersion).Scan(&title)
	return title, err == nil
}

// DeleteSessionIfUnchanged prunes a row only if it still matches the snapshot
// taken before discovery. A concurrent refresh may already have updated it.
func (s *Store) DeleteSessionIfUnchanged(path string, st SessionStamp) error {
	_, err := s.db.Exec(`DELETE FROM sessions WHERE path=? AND source=?
		AND mtime_ns=? AND size=? AND title_version=?`,
		path, st.Source, st.mtimeNs, st.size, st.titleVersion)
	return err
}

// ListSessions returns one entry per session, newest-activity first, from the
// sessions registry joined with pin and summary state. When several transcripts
// carry the same session ID, it returns the one SessionByID resolves to.
func (s *Store) ListSessions(f Filter) ([]SessionMeta, error) {
	var conds []string
	var args []any
	if f.Source != "" {
		conds = append(conds, "m.source=?")
		args = append(args, f.Source)
	}
	if f.Project != "" {
		conds = append(conds, "m.project LIKE ? ESCAPE '\\'")
		args = append(args, likeContains(f.Project))
	}
	if f.Since > 0 {
		conds = append(conds, "m.last_ts>=?")
		args = append(args, f.Since)
	}
	where := ""
	if len(conds) > 0 {
		where = " AND " + strings.Join(conds, " AND ")
	}
	q := `SELECT m.source, m.session_id, COALESCE(m.project,''), COALESCE(m.title,''),
			m.first_ts, m.last_ts, m.msg_count, m.path, COALESCE(m.mode,''),
			CASE WHEN p.session_id IS NOT NULL THEN 1 ELSE 0 END,
			COALESCE(p.pinned_at,0),
			CASE WHEN sm.session_id IS NOT NULL THEN 1 ELSE 0 END
		FROM sessions m
		LEFT JOIN pins p       ON p.source=m.source  AND p.session_id=m.session_id
		LEFT JOIN summaries sm ON sm.source=m.source AND sm.session_id=m.session_id
		WHERE 1=1` + where + `
		ORDER BY m.last_ts DESC, m.path ASC`
	rows, err := s.db.Query(q, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []SessionMeta{}
	seen := map[SessionRef]bool{}
	for rows.Next() {
		var m SessionMeta
		var pinned, hasSummary int
		if err := rows.Scan(&m.Source, &m.SessionID, &m.Project, &m.Title,
			&m.FirstTs, &m.LastTs, &m.MsgCount, &m.Path, &m.Mode,
			&pinned, &m.PinnedAt, &hasSummary); err != nil {
			return nil, err
		}
		ref := SessionRef{Source: m.Source, SessionID: m.SessionID}
		if seen[ref] {
			continue
		}
		seen[ref] = true
		m.Pinned = pinned == 1
		m.HasSummary = hasSummary == 1
		m.Archived = IsArchived(m.Source, m.Path)
		out = append(out, m)
	}
	return out, rows.Err()
}

// IsArchived reports whether a transcript is a Codex archive, which lives under
// ~/.codex/archived_sessions/. Claude has no archive concept at the tool level.
func IsArchived(source, path string) bool {
	return source == "codex" && strings.Contains(path, "/archived_sessions/")
}

// SessionByID resolves a session_id to its source, project (cwd), and transcript
// path from the registry, preferring the most recently active row if duplicates exist.
func (s *Store) SessionByID(sessionID string) (source, project, path string, ok bool, err error) {
	err = s.db.QueryRow(
		`SELECT source, COALESCE(project,''), path FROM sessions WHERE session_id=?
		 ORDER BY last_ts DESC, path ASC LIMIT 1`,
		sessionID).Scan(&source, &project, &path)
	if err == sql.ErrNoRows {
		return "", "", "", false, nil
	}
	if err != nil {
		return "", "", "", false, err
	}
	return source, project, path, true, nil
}

// SessionSize returns the size from the stamp a session was last read with, or 0
// if the registry doesn't have it.
func (s *Store) SessionSize(path string) (size int64, err error) {
	err = s.db.QueryRow(`SELECT size FROM sessions WHERE path=?`, path).Scan(&size)
	if err == sql.ErrNoRows {
		return 0, nil
	}
	return size, err
}

// SetSessionSize records that a session was read with another size since. The
// rest of the row stays outdated, so the next refresh still reads the session.
func (s *Store) SetSessionSize(path string, size int64) error {
	_, err := s.db.Exec(`UPDATE sessions SET size=? WHERE path=?`, size, path)
	return err
}

// --- pins -------------------------------------------------------------------

func (s *Store) Pin(source, sessionID string, at int64) error {
	_, err := s.db.Exec(`INSERT INTO pins(source, session_id, pinned_at) VALUES(?,?,?)
		ON CONFLICT(source, session_id) DO UPDATE SET pinned_at=excluded.pinned_at`,
		source, sessionID, at)
	return err
}

func (s *Store) Unpin(source, sessionID string) error {
	_, err := s.db.Exec(`DELETE FROM pins WHERE source=? AND session_id=?`, source, sessionID)
	return err
}

// PinnedSourceByID resolves a pinned session_id to its source directly from the
// pins table, so unpin works even after a transcript has been deleted and pruned.
func (s *Store) PinnedSourceByID(sessionID string) (source string, ok bool, err error) {
	err = s.db.QueryRow(`SELECT source FROM pins WHERE session_id=? ORDER BY pinned_at DESC, source ASC LIMIT 1`,
		sessionID).Scan(&source)
	if err == sql.ErrNoRows {
		return "", false, nil
	}
	return source, err == nil, err
}

// --- summaries --------------------------------------------------------------

// CachedSummaryByID finds a saved summary without needing a registry row or
// reading the transcript. Session IDs are unique across the sources. When model
// is non-empty, only a summary generated by that model counts as a hit.
func (s *Store) CachedSummaryByID(sessionID, model string) (source, summary string, hit bool, err error) {
	if model != "" {
		err = s.db.QueryRow(`SELECT source, summary FROM summaries WHERE session_id=? AND COALESCE(model,'')=?
			ORDER BY created_at DESC, source LIMIT 1`, sessionID, model).Scan(&source, &summary)
	} else {
		err = s.db.QueryRow(`SELECT source, summary FROM summaries WHERE session_id=?
			ORDER BY created_at DESC, source LIMIT 1`, sessionID).Scan(&source, &summary)
	}
	if err == sql.ErrNoRows {
		return "", "", false, nil
	}
	return source, summary, err == nil, err
}

// GetSummary returns a cached summary if present and (when mtimeNs>0) still
// fresh for the current transcript mtime. When model is non-empty, only a
// summary generated by that model counts as a hit.
func (s *Store) GetSummary(source, sessionID string, mtimeNs int64, model string) (string, bool, error) {
	var summary, cachedModel string
	var cachedMtime int64
	err := s.db.QueryRow(`SELECT summary, file_mtime_ns, COALESCE(model,'') FROM summaries WHERE source=? AND session_id=?`,
		source, sessionID).Scan(&summary, &cachedMtime, &cachedModel)
	if err == sql.ErrNoRows {
		return "", false, nil
	}
	if err != nil {
		return "", false, err
	}
	if mtimeNs > 0 && cachedMtime != mtimeNs {
		return "", false, nil // transcript changed since this summary
	}
	if model != "" && cachedModel != model {
		return "", false, nil // caller explicitly asked for a different model
	}
	return summary, true, nil
}

func (s *Store) SetSummary(source, sessionID string, mtimeNs int64, model, summary string, createdAt int64) error {
	_, err := s.db.Exec(`INSERT INTO summaries(source, session_id, file_mtime_ns, model, summary, created_at)
		VALUES(?,?,?,?,?,?)
		ON CONFLICT(source, session_id) DO UPDATE SET
			file_mtime_ns=excluded.file_mtime_ns, model=excluded.model,
			summary=excluded.summary, created_at=excluded.created_at`,
		source, sessionID, mtimeNs, model, summary, createdAt)
	return err
}
