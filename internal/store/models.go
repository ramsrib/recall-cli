package store

import "database/sql"

// The index has a current model and sometimes a requested one.
//
// The current model is what searches embed their query with, so it changes only
// in the transaction that saves vectors from it (SaveEmbeddings), or by
// AdoptModel, which checks that there are some. The requested model is a switch
// that hasn't happened yet. It lets a plain `recall index` finish one that
// Ollama was offline for, or that was interrupted.
//
// Either can also have an exec request: `--embed-exec` was asked for with that
// model, and stands until no chunk of any session waits for the model.
const (
	currentModelKey   = "embed_model"
	provenModelKey    = "embed_model_proven"
	requestedModelKey = "requested_embed_model"
	execRequestPrefix = "embed_exec:" // followed by the model
	otherDimsKey      = "embed_dims_changed"
	otherExecDimsKey  = "embed_exec_dims_changed"
)

// CurrentModel is the model searches use, or "" before any vector is saved.
//
// Older versions recorded a model before it had returned anything, so a missing
// or mistyped one could replace a working one. Those didn't write
// provenModelKey. Without it, a recorded model that has no vectors was only ever
// a request: it gives way to the stored model with the most vectors. If there are
// none at all, there is no current model, and nextModel tries the recorded one.
func (s *Store) CurrentModel() (string, error) { return currentModel(s.db) }

func currentModel(q querier) (string, error) {
	var recorded string
	var trusted bool
	err := q.QueryRow(`SELECT value, value IN (SELECT value FROM meta WHERE key=?2)
			OR EXISTS(SELECT 1 FROM chunks WHERE embed_model=m.value AND length(embedding)>0)
			OR EXISTS(SELECT 1 FROM chunks c JOIN files f ON f.path=c.file_path
				WHERE c.embed_model IS NULL AND f.embed_model=m.value AND length(c.embedding)>0)
		FROM meta m WHERE key=?1`, currentModelKey, provenModelKey).Scan(&recorded, &trusted)
	if err != nil && err != sql.ErrNoRows {
		return "", err
	}
	if trusted && recorded != "" {
		return recorded, nil
	}
	// Before the locked repair, a vector without a model has its file's.
	var stored string
	err = q.QueryRow(`SELECT model FROM (
			SELECT embed_model AS model FROM chunks WHERE embed_model>'' AND length(embedding)>0
			UNION ALL
			SELECT f.embed_model FROM chunks c JOIN files f ON f.path=c.file_path
			WHERE c.embed_model IS NULL AND f.embed_model>'' AND length(c.embedding)>0
		) GROUP BY model ORDER BY COUNT(*) DESC, model LIMIT 1`).Scan(&stored)
	if err == sql.ErrNoRows {
		return "", nil
	}
	return stored, err
}

type querier interface {
	QueryRow(query string, args ...any) *sql.Row
}

// RequestedModel is the model of an unfinished switch, or "".
func (s *Store) RequestedModel() (string, error) { return s.GetMeta(requestedModelKey) }

// NextModel is what an index run without an explicit model uses.
func (s *Store) NextModel() (string, error) { return nextModel(s.db) }

func nextModel(q querier) (model string, err error) {
	err = q.QueryRow(`SELECT value FROM meta WHERE key=? AND value<>''`, requestedModelKey).Scan(&model)
	if err != sql.ErrNoRows {
		return model, err
	}
	if model, err = currentModel(q); err != nil || model != "" {
		return model, err
	}
	err = q.QueryRow(`SELECT value FROM meta WHERE key=?`, currentModelKey).Scan(&model)
	if err == sql.ErrNoRows {
		return "", nil
	}
	return model, err
}

// ExecRequested reports whether an earlier run was asked to embed exec sessions
// with model and hasn't finished.
func (s *Store) ExecRequested(model string) (bool, error) { return execRequested(s.db, model) }

func execRequested(q querier, model string) (requested bool, err error) {
	err = q.QueryRow(`SELECT EXISTS(SELECT 1 FROM meta WHERE key=?)`, execRequestPrefix+model).Scan(&requested)
	return requested, err
}

// RequestModel records what an index run is about to do, replacing any earlier
// request. Asking for the current model cancels a switch.
func (s *Store) RequestModel(model string, exec bool) error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	current, err := currentModel(tx)
	if err != nil {
		return err
	}
	if model == current {
		_, err = tx.Exec(`DELETE FROM meta WHERE key=?`, requestedModelKey)
	} else {
		_, err = tx.Exec(`INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)`, requestedModelKey, model)
	}
	if err != nil {
		return err
	}
	if current == "" { // this request replaces one recorded by an older version
		if _, err := tx.Exec(`DELETE FROM meta WHERE key=?`, currentModelKey); err != nil {
			return err
		}
	}
	if exec {
		_, err = tx.Exec(`INSERT OR IGNORE INTO meta(key,value) VALUES(?,'1')`, execRequestPrefix+model)
	} else {
		_, err = tx.Exec(`DELETE FROM meta WHERE key=?`, execRequestPrefix+model)
	}
	if err != nil {
		return err
	}
	if err := keepExecRequests(tx, current, model); err != nil {
		return err
	}
	return tx.Commit()
}

// FinishExecRequest forgets the exec request of a model that has nothing left
// to embed.
func (s *Store) FinishExecRequest(model string) error {
	_, err := s.db.Exec(`DELETE FROM meta WHERE key=?`, execRequestPrefix+model)
	return err
}

// CancelModelRequest forgets a switch that failed, so that later plain runs
// don't repeat it.
func (s *Store) CancelModelRequest() error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err := tx.Exec(`DELETE FROM meta WHERE key=?`, requestedModelKey); err != nil {
		return err
	}
	current, err := currentModel(tx)
	if err != nil {
		return err
	}
	if err := keepExecRequests(tx, current, current); err != nil {
		return err
	}
	return tx.Commit()
}

// keepExecRequests drops the exec requests of all but the two given models.
func keepExecRequests(tx *sql.Tx, a, b string) error {
	_, err := tx.Exec(`DELETE FROM meta WHERE substr(key,1,length(?1))=?1 AND key NOT IN (?1||?2, ?1||?3)`,
		execRequestPrefix, a, b)
	return err
}

// AdoptModel makes model current if the index holds a vector from it.
func (s *Store) AdoptModel(model string) (adopted bool, err error) {
	tx, err := s.db.Begin()
	if err != nil {
		return false, err
	}
	defer tx.Rollback()
	if err := tx.QueryRow(`SELECT EXISTS(SELECT 1 FROM chunks WHERE embed_model=? AND length(embedding)>0)`,
		model).Scan(&adopted); err != nil || !adopted {
		return false, err
	}
	if err := setCurrentModel(tx, model); err != nil {
		return false, err
	}
	return true, tx.Commit()
}

// setCurrentModel must run in a transaction that has seen or saved a vector from
// model. It completes any switch.
func setCurrentModel(tx *sql.Tx, model string) error {
	for _, key := range []string{currentModelKey, provenModelKey} {
		if _, err := tx.Exec(`INSERT INTO meta(key,value) VALUES(?,?)
			ON CONFLICT(key) DO UPDATE SET value=excluded.value WHERE value<>excluded.value`, key, model); err != nil {
			return err
		}
	}
	if _, err := tx.Exec(`DELETE FROM meta WHERE key=?`, requestedModelKey); err != nil {
		return err
	}
	return keepExecRequests(tx, model, model)
}

// A model can start returning vectors of another size under the same name, after
// an update for example. They can't be compared with the stored ones. A search
// notices, but only an index run may change vectors, so the search leaves a note
// and the run checks the size itself before acting on it.
//
// A run may only drop vectors that it is going to replace, so exec sessions have
// a note of their own, which waits for a run that embeds them.

// ReportOtherDims notes that model returned a vector of a size that differs from
// some of its stored ones, in interactive sessions, exec sessions or both.
func (s *Store) ReportOtherDims(model string, interactive, exec bool) error {
	if interactive {
		if err := s.SetMeta(otherDimsKey, model); err != nil {
			return err
		}
	}
	if exec {
		return s.SetMeta(otherExecDimsKey, model)
	}
	return nil
}

// OtherDimsReported reports whether there is a note about model for the
// sessions a run embeds.
func (s *Store) OtherDimsReported(model string, includeExec bool) (noted bool, err error) {
	err = s.db.QueryRow(`SELECT EXISTS(SELECT 1 FROM meta WHERE value=? AND (key=? OR (? AND key=?)))`,
		model, otherDimsKey, includeExec, otherExecDimsKey).Scan(&noted)
	return noted, err
}

// HasOtherDims compares dims with the model's oldest stored vector among the
// interactive sessions, and among the exec ones if they are included.
func (s *Store) HasOtherDims(model string, dims int, includeExec bool) (bool, error) {
	scopes := []string{"<>"}
	if includeExec {
		scopes = append(scopes, "=")
	}
	for _, is := range scopes {
		var size int
		err := s.db.QueryRow(`SELECT length(c.embedding) FROM chunks c JOIN files f ON f.path=c.file_path
			WHERE c.embed_model=? AND length(c.embedding)>0 AND f.mode`+is+`'exec' ORDER BY c.id LIMIT 1`, model).Scan(&size)
		if err == sql.ErrNoRows {
			continue
		}
		if err != nil || size != dims*4 {
			return err == nil, err
		}
	}
	return false, nil
}

// DropOtherDims removes the model's vectors that don't have dims dimensions, so
// that their chunks are embedded again. It leaves exec sessions alone unless
// they are included, and reports whether any of them need the same. dims must
// come from a vector the model has just returned.
func (s *Store) DropOtherDims(model string, dims int, includeExec bool) (execLeft bool, err error) {
	tx, err := s.db.Begin()
	if err != nil {
		return false, err
	}
	defer tx.Rollback()
	if _, err := tx.Exec(`UPDATE chunks SET embed_model='', embedding=NULL
		WHERE embed_model=?1 AND length(embedding)<>?2
		AND (?3 OR file_path IN (SELECT path FROM files WHERE mode<>'exec'))`, model, dims*4, includeExec); err != nil {
		return false, err
	}
	if _, err := tx.Exec(`DELETE FROM meta WHERE key IN (?,?) AND value=?`, otherDimsKey, otherExecDimsKey, model); err != nil {
		return false, err
	}
	if err := tx.QueryRow(`SELECT EXISTS(SELECT 1 FROM chunks WHERE embed_model=? AND length(embedding)<>?)`,
		model, dims*4).Scan(&execLeft); err != nil {
		return false, err
	}
	if execLeft {
		if _, err := tx.Exec(`INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)`, otherExecDimsKey, model); err != nil {
			return false, err
		}
	}
	return execLeft, tx.Commit()
}
