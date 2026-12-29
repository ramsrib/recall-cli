package store

import (
	"database/sql"
	"encoding/json"

	"github.com/ramsrib/recall-cli/internal/safehttp"
)

// IndexRun is one recorded `recall index`. Files holds the costliest files it
// indexed, slowest first, so a run that took long says why.
type IndexRun struct {
	id              int64
	StartedAt       int64     `json:"started_at"`
	DurationMs      int64     `json:"duration_ms"`
	EmbedMs         int64     `json:"embed_ms"`
	Status          string    `json:"status"` // running | ok | error | interrupted | locked
	Error           string    `json:"error,omitempty"`
	Model           string    `json:"model"`
	Host            string    `json:"host"`
	Interactive     bool      `json:"interactive"`
	New             int       `json:"new"`
	Appended        int       `json:"appended"`
	Changed         int       `json:"changed"`
	Remodeled       int       `json:"remodeled"`
	Skipped         int       `json:"skipped"`
	Deleted         int       `json:"deleted"`
	Chunks          int       `json:"chunks"`
	PendingChunks   int       `json:"pending_chunks"`
	EmbedError      string    `json:"embed_error"`
	TextCompletedAt int64     `json:"text_completed_at,omitempty"`
	Files           []RunFile `json:"files,omitempty"`
}

// RunFile is what indexing one file cost within a run.
type RunFile struct {
	Path    string `json:"path"`
	How     string `json:"how"` // new | appended | changed | remodeled (any batch committed)
	Chunks  int    `json:"chunks"`
	Ms      int64  `json:"ms"`
	EmbedMs int64  `json:"embed_ms"`
}

// InterruptAbandonedIndexRuns is called with the exclusive index lock held,
// before changing the index. Any remaining running rows belong to dead
// processes. Each checkpoint already records pending chunks for that run's
// embedding scope and commits together with any vectors written.
func (s *Store) InterruptAbandonedIndexRuns() error {
	_, err := s.db.Exec(`UPDATE index_runs SET status='interrupted',
		error='index process exited before recording completion'
		WHERE status='running'`)
	return err
}

const runsRedactedKey = "run_credentials_removed_v1"

// redact removes credentials saved by versions that recorded OLLAMA_HOST with
// its user info.
func (r *IndexRun) redact() (changed bool) {
	host, runErr, embedErr := r.Host, r.Error, r.EmbedError
	r.Host = safehttp.DisplayURL(host)
	r.Error, r.EmbedError = safehttp.RedactError(runErr), safehttp.RedactError(embedErr)
	return r.Host != host || r.Error != runErr || r.EmbedError != embedErr
}

// RemoveSavedCredentials cleans the whole run history once. It is called with
// the exclusive index lock held. Reading a run redacts it too, for a history
// that no index run has cleaned yet.
func (s *Store) RemoveSavedCredentials() error {
	if done, err := s.GetMeta(runsRedactedKey); err != nil || done != "" {
		return err
	}
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	rows, err := tx.Query(`SELECT id, host, COALESCE(error,''), embed_error FROM index_runs`)
	if err != nil {
		return err
	}
	defer rows.Close()
	var dirty []IndexRun
	for rows.Next() {
		var r IndexRun
		if err := rows.Scan(&r.id, &r.Host, &r.Error, &r.EmbedError); err != nil {
			return err
		}
		if r.redact() {
			dirty = append(dirty, r)
		}
	}
	if err := rows.Err(); err != nil {
		return err
	}
	for _, r := range dirty {
		if _, err := tx.Exec(`UPDATE index_runs SET host=?, error=?, embed_error=? WHERE id=?`,
			r.Host, r.Error, r.EmbedError, r.id); err != nil {
			return err
		}
	}
	if _, err := tx.Exec(`INSERT OR IGNORE INTO meta(key,value) VALUES(?, '1')`, runsRedactedKey); err != nil {
		return err
	}
	return tx.Commit()
}

// RecordLockedRun reads the last committed pending count without contending
// for the writer. History logging is best-effort and does not wait for a lock.
// When inheritModel is true, it prefers the model recorded in the DB, if any.
func RecordLockedRun(path string, r *IndexRun, inheritModel, includeExec bool) {
	if db, err := openDatabase(path, "mode=ro"); err == nil {
		if inheritModel {
			if recorded, err := nextModel(db); err == nil && recorded != "" {
				r.Model = recorded
			}
		}
		if requested, err := execRequested(db, r.Model); err == nil && requested {
			includeExec = true
		}
		var hasMode bool
		if err := db.QueryRow(`SELECT EXISTS(SELECT 1 FROM pragma_table_info('files') WHERE name='mode')`).Scan(&hasMode); err == nil {
			if hasMode {
				r.PendingChunks, _ = pendingChunks(db, r.Model, includeExec)
			} else {
				// Read a pre-mode schema as-is, including legacy empty vectors.
				_ = db.QueryRow(`SELECT COUNT(*) FROM chunks
					WHERE embed_model IS NOT ?1 OR (COALESCE(length(embedding),0)=0
						AND NOT EXISTS (SELECT 1 FROM meta WHERE key=?2))`,
					r.Model, embeddingRepairKey).Scan(&r.PendingChunks)
			}
		}
		db.Close()
	}
	if db, err := openDatabase(path, "mode=rw&_pragma=busy_timeout%3D0"); err == nil {
		if err := writeIndexRun(db, r); err != nil {
			// The lock holder may be an older binary. Log using its schema
			// without migrating the database or waiting for the writer.
			var columns int
			err := db.QueryRow(`SELECT COUNT(*) FROM pragma_table_info('index_runs')
				WHERE name IN ('pending_chunks','embed_error','text_completed_at')`).Scan(&columns)
			if err == nil && columns < 3 {
				_, _ = db.Exec(`INSERT INTO index_runs
					(started_at, duration_ms, embed_ms, status, model, host, interactive,
					 n_new, n_appended, n_changed, n_remodeled, n_skipped, n_deleted, chunks)
					VALUES(?,?,0,?,?,?,?,0,0,0,0,0,0,0)`,
					r.StartedAt, r.DurationMs, r.Status, r.Model, r.Host, r.Interactive)
			}
		}
		db.Close()
	}
}

// LogIndexRun saves a checkpoint or final record. History has one row per run.
func (s *Store) LogIndexRun(r *IndexRun) error {
	return writeIndexRun(s.db, r)
}

func writeIndexRun(db interface {
	Exec(string, ...any) (sql.Result, error)
}, r *IndexRun) error {
	fileList := r.Files
	if fileList == nil {
		fileList = []RunFile{}
	}
	files, _ := json.Marshal(fileList)
	res, err := db.Exec(`INSERT OR REPLACE INTO index_runs
		(id, started_at, duration_ms, embed_ms, status, error, model, host, interactive,
		 n_new, n_appended, n_changed, n_remodeled, n_skipped, n_deleted, chunks, files,
		 pending_chunks, embed_error, text_completed_at)
		VALUES(NULLIF(?,0),?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`,
		r.id, r.StartedAt, r.DurationMs, r.EmbedMs, r.Status, r.Error, r.Model, r.Host, r.Interactive,
		r.New, r.Appended, r.Changed, r.Remodeled, r.Skipped, r.Deleted, r.Chunks, string(files),
		r.PendingChunks, r.EmbedError, r.TextCompletedAt)
	if err != nil {
		return err
	}
	r.id, err = res.LastInsertId()
	return err
}

// RecentIndexRuns returns the most recent index runs, newest first.
func (s *Store) RecentIndexRuns(limit int) ([]IndexRun, error) {
	rows, err := s.db.Query(`SELECT started_at, duration_ms, embed_ms, status, COALESCE(error,''),
		model, host, interactive, n_new, n_appended, n_changed, n_remodeled, n_skipped, n_deleted,
		chunks, COALESCE(files,''), pending_chunks, embed_error, COALESCE(text_completed_at,0)
		FROM index_runs ORDER BY started_at DESC, id DESC LIMIT ?`, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []IndexRun{}
	for rows.Next() {
		var r IndexRun
		var files sql.NullString
		if err := rows.Scan(&r.StartedAt, &r.DurationMs, &r.EmbedMs, &r.Status, &r.Error,
			&r.Model, &r.Host, &r.Interactive, &r.New, &r.Appended, &r.Changed, &r.Remodeled,
			&r.Skipped, &r.Deleted, &r.Chunks, &files, &r.PendingChunks, &r.EmbedError, &r.TextCompletedAt); err != nil {
			return nil, err
		}
		r.redact()
		if files.String != "" {
			_ = json.Unmarshal([]byte(files.String), &r.Files)
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

// LastTextUpdate uses the run history, ignoring runs stopped before the text
// pass finished. A successful old-format run completed text and embeddings.
func (s *Store) LastTextUpdate() (int64, error) {
	var ts int64
	err := s.db.QueryRow(`SELECT COALESCE(text_completed_at, started_at+duration_ms/1000)
		FROM index_runs WHERE text_completed_at>0 OR (text_completed_at IS NULL AND status='ok')
		ORDER BY started_at DESC, id DESC LIMIT 1`).Scan(&ts)
	if err == sql.ErrNoRows {
		return 0, nil
	}
	return ts, err
}
