package store

import (
	"database/sql"
	"fmt"
)

const (
	embeddingRepairKey    = "empty_embeddings_repaired_under_lock"
	fileModelsVerifiedKey = "file_models_verified_v1"
)

// RepairEmptyEmbeddings upgrades legacy vectors while holding the exclusive
// index lock, so an in-flight older writer has already committed its vectors.
func (s *Store) RepairEmptyEmbeddings() error {
	// Build the covering index on the indexer path. Building it during Open
	// would make the first search after upgrade scan the chunks table.
	if _, err := s.db.Exec(`CREATE INDEX IF NOT EXISTS idx_chunks_file_model ON chunks(file_path, embed_model)`); err != nil {
		return fmt.Errorf("index chunk models by file: %w", err)
	}
	if err := s.repairEmptyEmbeddings(); err != nil {
		return err
	}
	return s.verifyFileModels()
}

func (s *Store) repairEmptyEmbeddings() error {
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
	if _, err := tx.Exec(`UPDATE chunks SET embed_model=(SELECT embed_model FROM files WHERE path=chunks.file_path)
		WHERE embed_model IS NULL AND length(embedding)>0
		AND EXISTS(SELECT 1 FROM files WHERE path=chunks.file_path AND COALESCE(embed_model,'')<>'')`); err != nil {
		return fmt.Errorf("backfill legacy chunk models: %w", err)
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

// Verify the manifest once before using it to rule out pending work. Guards
// keep nonempty file models accurate across both current and older writers.
// An empty or older file model still requires counting its actual chunks.
func (s *Store) verifyFileModels() error {
	if done, err := s.GetMeta(fileModelsVerifiedKey); err != nil || done != "" {
		return err
	}
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	result, err := tx.Exec(`INSERT OR IGNORE INTO meta(key,value) VALUES(?, '1')`, fileModelsVerifiedKey)
	if err != nil {
		return err
	}
	if n, err := result.RowsAffected(); err != nil || n == 0 {
		return err
	}

	const invalidateFile = `UPDATE files SET embed_model='' WHERE path=new.file_path
		AND COALESCE(embed_model,'')<>'' AND embed_model IS NOT new.embed_model;`
	const verifyFile = `WHEN COALESCE(new.embed_model,'')<>''
		AND EXISTS (SELECT 1 FROM chunks WHERE file_path=new.path AND embed_model IS NOT new.embed_model)
		BEGIN UPDATE files SET embed_model='' WHERE path=new.path; END`
	for _, q := range []string{
		`UPDATE files SET embed_model='' WHERE COALESCE(embed_model,'')<>''
			AND EXISTS (SELECT 1 FROM chunks WHERE file_path=files.path AND embed_model IS NOT files.embed_model)`,
		`CREATE TRIGGER files_model_insert AFTER INSERT ON files ` + verifyFile,
		`CREATE TRIGGER files_model_update AFTER UPDATE OF embed_model ON files ` + verifyFile,
		`CREATE TRIGGER chunks_model_insert AFTER INSERT ON chunks BEGIN ` + invalidateFile + ` END`,
		`CREATE TRIGGER chunks_model_update AFTER UPDATE OF file_path, embed_model ON chunks BEGIN ` + invalidateFile + ` END`,
	} {
		if _, err := tx.Exec(q); err != nil {
			return fmt.Errorf("verify file models: %w", err)
		}
	}
	return tx.Commit()
}

// PendingChunks counts missing and other-model vectors for interactive sessions.
func (s *Store) PendingChunks(model string) (int, error) {
	return s.PendingChunksAll(model, false)
}

func (s *Store) PendingChunksAll(model string, includeExec bool) (int, error) {
	return pendingChunks(s.db, model, includeExec)
}

// Count from the chunk models even when files.embed_model is stale. Separate
// range counts let SQLite seek past the completed chunks in the covering
// index. Before the locked upgrade, usable NULL-model vectors inherit the
// legacy model from their file, and same-model empty vectors are still pending.
const pendingPerFile = `
	(SELECT COUNT(*) FROM chunks WHERE file_path=f.path AND embed_model < ?1)
	+ (SELECT COUNT(*) FROM chunks WHERE file_path=f.path AND embed_model > ?1)
	+ CASE WHEN EXISTS (SELECT 1 FROM meta WHERE key=?2) THEN
		(SELECT COUNT(*) FROM chunks WHERE file_path=f.path AND embed_model IS NULL)
	  ELSE
		(SELECT COUNT(*) FROM chunks WHERE file_path=f.path AND embed_model IS NULL
			AND (f.embed_model IS NOT ?1 OR COALESCE(length(embedding),0)=0))
		+ (SELECT COUNT(*) FROM chunks WHERE file_path=f.path AND embed_model=?1 AND COALESCE(length(embedding),0)=0)
	  END`

// The global model index answers this in a few seeks once all vectors are
// up to date. The empty-vector check is still necessary before locked repair.
const anyPendingChunks = `(
	NOT EXISTS (SELECT 1 FROM meta WHERE key=?2)
	OR EXISTS (SELECT 1 FROM chunks WHERE embed_model < ?1)
	OR EXISTS (SELECT 1 FROM chunks WHERE embed_model > ?1)
	OR EXISTS (SELECT 1 FROM chunks WHERE embed_model IS NULL)
)`

const verifiedFileModels = `EXISTS (
	SELECT 1 FROM meta WHERE key='` + fileModelsVerifiedKey + `'
)`

// Separate the verified and legacy queries so the verified query can seek
// directly to incomplete files. Count the actual chunks in either case.
func eligibleFiles(scope string) string {
	const columns = `SELECT path, source, mode, embed_model FROM files f WHERE `
	return columns + verifiedFileModels + scope + `
		AND (f.embed_model < ?1 OR f.embed_model > ?1 OR f.embed_model IS NULL)
		UNION ALL ` + columns + "NOT " + verifiedFileModels + scope
}

func pendingFileScope(includeExec bool) string {
	if includeExec {
		return ""
	}
	return " AND f.mode <> 'exec'"
}

func pendingChunks(db *sql.DB, model string, includeExec bool) (int, error) {
	var n int
	err := db.QueryRow(`SELECT CASE WHEN `+anyPendingChunks+` THEN
		(SELECT COALESCE(SUM(`+pendingPerFile+`),0) FROM (`+eligibleFiles(pendingFileScope(includeExec))+`) f)
		ELSE 0 END`, model, embeddingRepairKey).Scan(&n)
	return n, err
}

// SetEmptyFilesModel marks textless files complete without contacting Ollama.
func (s *Store) SetEmptyFilesModel(model string) error {
	_, err := s.db.Exec(`UPDATE files SET embed_model=? WHERE COALESCE(embed_model,'')<>?
		AND NOT EXISTS (SELECT 1 FROM chunks WHERE file_path=files.path)`, model, model)
	return err
}

type PendingFile struct {
	Path, Source, Mode string
	Chunks             int
}

func (s *Store) PendingFiles(model string, includeExec bool) ([]PendingFile, error) {
	return s.pendingFiles(model, pendingFileScope(includeExec))
}

func (s *Store) PendingExecFiles(model string) ([]PendingFile, error) {
	return s.pendingFiles(model, " AND f.mode = 'exec'")
}

func (s *Store) pendingFiles(model, scope string) ([]PendingFile, error) {
	rows, err := s.db.Query(`WITH pending AS MATERIALIZED (
		SELECT f.path, f.source, f.mode, `+pendingPerFile+` AS chunks
		FROM (`+eligibleFiles(scope)+`) f WHERE `+anyPendingChunks+`
	) SELECT path, source, mode, chunks FROM pending WHERE chunks>0 ORDER BY (mode = 'exec'), path`, model, embeddingRepairKey)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var files []PendingFile
	for rows.Next() {
		var f PendingFile
		if err := rows.Scan(&f.Path, &f.Source, &f.Mode, &f.Chunks); err != nil {
			return nil, err
		}
		files = append(files, f)
	}
	return files, rows.Err()
}

type PendingChunk struct {
	ID                         int64
	Project, Title, Role, Text string
}

func (s *Store) PendingBatch(path, model string, afterID int64, limit int) ([]PendingChunk, error) {
	return s.PendingBatchWithOptions(path, model, afterID, limit, false)
}

func (s *Store) PendingBatchWithOptions(path, model string, afterID int64, limit int, includeExec bool) ([]PendingChunk, error) {
	rows, err := s.db.Query(`SELECT c.id, COALESCE(c.project,''), COALESCE(c.title,''), COALESCE(c.role,''), c.text
		FROM chunks c JOIN files f ON f.path=c.file_path
		WHERE c.file_path=? AND c.id>? AND COALESCE(c.embed_model,'')<>?`+pendingFileScope(includeExec)+` ORDER BY c.id LIMIT ?`,
		path, afterID, model, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var chunks []PendingChunk
	for rows.Next() {
		var c PendingChunk
		if err := rows.Scan(&c.ID, &c.Project, &c.Title, &c.Role, &c.Text); err != nil {
			return nil, err
		}
		chunks = append(chunks, c)
	}
	return chunks, rows.Err()
}

// SaveEmbeddings commits a batch, the file's model, the index's default model,
// and the optional run checkpoint together. It leaves text, row IDs, and the FTS mirror intact.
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
	if _, err := tx.Exec(`INSERT INTO meta(key,value) VALUES('embed_model',?)
		ON CONFLICT(key) DO UPDATE SET value=excluded.value WHERE value<>excluded.value`, model); err != nil {
		return err
	}
	if checkpoint != nil {
		if err := writeIndexRun(tx, checkpoint); err != nil {
			return fmt.Errorf("save embedding checkpoint: %w", err)
		}
	}
	return tx.Commit()
}
