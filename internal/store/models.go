package store

import "database/sql"

// The index has a current model and sometimes a requested one.
//
// The current model is what searches embed their query with, so it must have
// stored vectors: it changes only in the transaction that saves some
// (SaveEmbeddings), or by AdoptModel, which checks. The requested model is a
// switch that hasn't happened yet. It lets a plain `recall index` finish one
// that Ollama was offline for, or that was interrupted.
const (
	currentModelKey   = "embed_model"
	requestedModelKey = "requested_embed_model"
	otherDimsKey      = "embed_dims_changed"
)

// CurrentModel is the model searches use, or "" before any vector is saved.
func (s *Store) CurrentModel() (string, error) { return s.GetMeta(currentModelKey) }

// RequestedModel is the model of an unfinished switch, or "".
func (s *Store) RequestedModel() (string, error) { return s.GetMeta(requestedModelKey) }

// NextModel is what an index run without an explicit model uses.
func (s *Store) NextModel() (string, error) { return nextModel(s.db) }

func nextModel(db *sql.DB) (model string, err error) {
	err = db.QueryRow(`SELECT value FROM meta WHERE key IN (?1, ?2) AND value<>'' ORDER BY key=?1 DESC LIMIT 1`,
		requestedModelKey, currentModelKey).Scan(&model)
	if err == sql.ErrNoRows {
		return "", nil
	}
	return model, err
}

// RequestModel records the model an index run is about to use, replacing any
// earlier request. Asking for the current model cancels it.
func (s *Store) RequestModel(model string) error {
	current, err := s.CurrentModel()
	if err != nil {
		return err
	}
	if model == current {
		return s.CancelModelRequest()
	}
	return s.SetMeta(requestedModelKey, model)
}

// CancelModelRequest forgets a switch that failed, so that later plain runs
// don't repeat it.
func (s *Store) CancelModelRequest() error {
	_, err := s.db.Exec(`DELETE FROM meta WHERE key=?`, requestedModelKey)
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

func setCurrentModel(tx *sql.Tx, model string) error {
	if _, err := tx.Exec(`INSERT INTO meta(key,value) VALUES(?,?)
		ON CONFLICT(key) DO UPDATE SET value=excluded.value WHERE value<>excluded.value`, currentModelKey, model); err != nil {
		return err
	}
	_, err := tx.Exec(`DELETE FROM meta WHERE key=?`, requestedModelKey)
	return err
}

// A model can start returning vectors of another size under the same name, after
// an update for example. They can't be compared with the stored ones. A search
// notices, but only an index run may change vectors, so the search leaves a note
// and the run checks the size itself before acting on it.

// ReportOtherDims notes that model returned a vector of a size that differs from
// some of its stored ones.
func (s *Store) ReportOtherDims(model string) error { return s.SetMeta(otherDimsKey, model) }

// OtherDimsReported reports whether a search left a note about model.
func (s *Store) OtherDimsReported(model string) (bool, error) {
	noted, err := s.GetMeta(otherDimsKey)
	return noted == model, err
}

// HasOtherDims compares dims with the model's oldest stored vector.
func (s *Store) HasOtherDims(model string, dims int) (bool, error) {
	var size int
	err := s.db.QueryRow(`SELECT length(embedding) FROM chunks WHERE embed_model=? AND length(embedding)>0
		ORDER BY id LIMIT 1`, model).Scan(&size)
	if err == sql.ErrNoRows {
		return false, nil
	}
	return size != dims*4, err
}

// DropOtherDims removes the model's vectors that don't have dims dimensions, so
// that their chunks are embedded again, and clears the note. dims must come from
// a vector the model has just returned.
func (s *Store) DropOtherDims(model string, dims int) error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err := tx.Exec(`UPDATE chunks SET embed_model='', embedding=NULL
		WHERE embed_model=? AND length(embedding)<>?`, model, dims*4); err != nil {
		return err
	}
	if _, err := tx.Exec(`DELETE FROM meta WHERE key=? AND value=?`, otherDimsKey, model); err != nil {
		return err
	}
	return tx.Commit()
}
