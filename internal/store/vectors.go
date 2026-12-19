package store

import (
	"database/sql"
	"strings"
)

// ScanEmbeddings streams the vectors and the metadata needed to rank them.
// The callback must consume emb before returning and must not query the store
// while the cursor holds its connection.
func (s *Store) ScanEmbeddings(f Filter, embedModel string, fn func(id int64, source, sessionID, path, mode string, ts int64, emb []byte) error) error {
	where, args := f.where()
	if embedModel != "" {
		// Legacy chunks inherit the file's model until the indexer backfills them.
		where += " AND (c.embed_model=? OR (c.embed_model IS NULL AND f.embed_model=?))"
		args = append(args, embedModel, embedModel)
	}
	rows, err := s.db.Query(`SELECT c.id, c.source, COALESCE(c.session_id,''), c.file_path, f.mode, COALESCE(c.ts,0), c.embedding
		FROM chunks c JOIN files f ON f.path=c.file_path WHERE length(c.embedding)>0`+where, args...)
	if err != nil {
		return err
	}
	defer rows.Close()
	var id, ts int64
	var source, sessionID, path, mode string
	var emb sql.RawBytes
	for rows.Next() {
		if err := rows.Scan(&id, &source, &sessionID, &path, &mode, &ts, &emb); err != nil {
			return err
		}
		if err := fn(id, source, sessionID, path, mode, ts, emb); err != nil {
			return err
		}
	}
	return rows.Err()
}

// RowsByIDs fetches display metadata and text for the selected chunks.
func (s *Store) RowsByIDs(ids []int64) (map[int64]Row, error) {
	out := make(map[int64]Row, len(ids))
	// Stay below SQLite's legacy 999-variable limit.
	const batchSize = 900
	for len(ids) > 0 {
		n := min(len(ids), batchSize)
		args := make([]any, n)
		for i, id := range ids[:n] {
			args[i] = id
		}
		rows, err := s.db.Query(`SELECT c.id, c.source, COALESCE(c.session_id,''), COALESCE(c.project,''),
			COALESCE(c.title,''), COALESCE(c.role,''), c.text, c.file_path, f.mode, COALESCE(c.ts,0)
			FROM chunks c JOIN files f ON f.path=c.file_path
			WHERE c.id IN (?`+strings.Repeat(",?", n-1)+")", args...)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var r Row
			if err := rows.Scan(&r.ID, &r.Source, &r.SessionID, &r.Project, &r.Title,
				&r.Role, &r.Text, &r.Path, &r.Mode, &r.Ts); err != nil {
				rows.Close()
				return nil, err
			}
			out[r.ID] = r
		}
		if err := rows.Err(); err != nil {
			rows.Close()
			return nil, err
		}
		ids = ids[n:]
	}
	return out, nil
}
