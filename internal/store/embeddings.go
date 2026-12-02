package store

import (
	"database/sql"
	"fmt"
)

const embeddingRepairKey = "empty_embeddings_repaired_under_lock"

// RepairEmptyEmbeddings upgrades legacy vectors while holding the exclusive
// index lock, so an in-flight older writer has already committed its vectors.
func (s *Store) RepairEmptyEmbeddings() error {
	if done, err := s.GetMeta(embeddingRepairKey); err != nil || done != "" {
		return err
	}
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	result, err := tx.Exec(`INSERT OR IGNORE INTO meta(key,value) VALUES(?, '1')`, embeddingRepairKey)
	if err != nil {
		return err
	}
	if n, err := result.RowsAffected(); err != nil || n == 0 {
		return err // a concurrent open already repaired this database
	}
	if _, err := tx.Exec(`UPDATE files SET embed_model='' WHERE COALESCE(embed_model,'')<>''
		AND path IN (SELECT file_path FROM chunks WHERE COALESCE(length(embedding),0)=0)`); err != nil {
		return fmt.Errorf("repair file models: %w", err)
	}
	if _, err := tx.Exec(`UPDATE chunks SET embed_model='', embedding=NULL
		WHERE COALESCE(length(embedding),0)=0 AND (embedding IS NOT NULL OR embed_model IS NOT '')`); err != nil {
		return fmt.Errorf("repair empty embeddings: %w", err)
	}
	return tx.Commit()
}

// PendingChunks counts missing and other-model vectors from the model index.
func (s *Store) PendingChunks(model string) (int, error) {
	return pendingChunks(s.db, model)
}

func pendingChunks(db *sql.DB, model string) (int, error) {
	// Use the model index for the ordinary count. Until the locked repair
	// commits, same-model rows with legacy empty vectors are pending too.
	var n int
	err := db.QueryRow(`SELECT
		(SELECT COUNT(*) FROM chunks WHERE embed_model < ?1 OR embed_model > ?1 OR embed_model IS NULL)
		+ CASE WHEN EXISTS (SELECT 1 FROM meta WHERE key=?2) THEN 0
			ELSE (SELECT COUNT(*) FROM chunks WHERE embed_model=?1 AND COALESCE(length(embedding),0)=0)
		END`, model, embeddingRepairKey).Scan(&n)
	return n, err
}

// SetEmptyFilesModel marks textless files complete without contacting Ollama.
func (s *Store) SetEmptyFilesModel(model string) error {
	_, err := s.db.Exec(`UPDATE files SET embed_model=? WHERE COALESCE(embed_model,'')<>?
		AND NOT EXISTS (SELECT 1 FROM chunks WHERE file_path=files.path)`, model, model)
	return err
}

type PendingFile struct {
	Path, Source string
	Chunks       int
}

func (s *Store) PendingFiles(model string) ([]PendingFile, error) {
	rows, err := s.db.Query(`SELECT f.path, f.source, COUNT(*) FROM chunks c
		JOIN files f ON c.file_path=f.path
		WHERE c.embed_model < ?1 OR c.embed_model > ?1 OR c.embed_model IS NULL
		GROUP BY f.path ORDER BY f.path`, model)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var files []PendingFile
	for rows.Next() {
		var f PendingFile
		if err := rows.Scan(&f.Path, &f.Source, &f.Chunks); err != nil {
			return nil, err
		}
		files = append(files, f)
	}
	return files, rows.Err()
}

type PendingChunk struct {
	ID   int64
	Text string
}

func (s *Store) PendingBatch(path, model string, afterID int64, limit int) ([]PendingChunk, error) {
	rows, err := s.db.Query(`SELECT id, text FROM chunks
		WHERE file_path=? AND id>? AND COALESCE(embed_model,'')<>? ORDER BY id LIMIT ?`,
		path, afterID, model, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var chunks []PendingChunk
	for rows.Next() {
		var c PendingChunk
		if err := rows.Scan(&c.ID, &c.Text); err != nil {
			return nil, err
		}
		chunks = append(chunks, c)
	}
	return chunks, rows.Err()
}

// SaveEmbeddings commits a batch, the file's model, and the optional run
// checkpoint together. It leaves text, row IDs, and the FTS mirror intact.
func (s *Store) SaveEmbeddings(path, model string, batch []PendingChunk, vectors [][]float32, last bool, checkpoint *IndexRun) error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	stmt, err := tx.Prepare(`UPDATE chunks SET embedding=?, embed_model=?
		WHERE id=? AND file_path=? AND text=? AND COALESCE(embed_model,'')<>?`)
	if err != nil {
		return err
	}
	defer stmt.Close()
	for i, c := range batch {
		result, err := stmt.Exec(encodeVec(vectors[i]), model, c.ID, path, c.Text, model)
		if err != nil {
			return err
		}
		if n, err := result.RowsAffected(); err != nil || n != 1 {
			if err != nil {
				return err
			}
			return fmt.Errorf("%w: chunk %d changed", ErrStale, c.ID)
		}
	}
	fileModel := ""
	if last {
		fileModel = model
	}
	if _, err := tx.Exec(`UPDATE files SET embed_model=CASE WHEN ?<>'' AND NOT EXISTS (
		SELECT 1 FROM chunks WHERE file_path=? AND COALESCE(embed_model,'')<>?
	) THEN ? ELSE '' END WHERE path=?`, fileModel, path, model, fileModel, path); err != nil {
		return err
	}
	if checkpoint != nil {
		if err := writeIndexRun(tx, checkpoint); err != nil {
			return fmt.Errorf("save embedding checkpoint: %w", err)
		}
	}
	return tx.Commit()
}
