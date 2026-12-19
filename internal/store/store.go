// Package store is the SQLite-backed index: a per-file freshness manifest, the
// chunk table (text + float32 embedding BLOB), and an FTS5 full-text mirror.
// Vector search is brute-force cosine in Go; full-text is FTS5/BM25. There is
// no cgo and no extension — pure modernc.org/sqlite.
package store

import (
	"database/sql"
	"encoding/binary"
	"math"
	"net/url"
	"os"
	"path/filepath"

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
	if err := tightenMode(dir, 0o700); err != nil {
		return "", err
	}
	return filepath.Join(dir, "index.db"), nil
}

func Open(path string) (*Store, error) {
	if path != ":memory:" {
		if f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o600); err == nil {
			_ = f.Close()
		}
		if err := tightenMode(path, 0o600); err != nil {
			return nil, err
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

// WithReadSnapshot runs fn inside a deferred SQLite read transaction so every
// query in fn sees one consistent WAL snapshot without acquiring a write lock.
// Do not perform slow network I/O inside fn.
func (s *Store) WithReadSnapshot(fn func() error) error {
	if _, err := s.db.Exec(`BEGIN DEFERRED`); err != nil {
		return err
	}
	defer func() { _, _ = s.db.Exec(`ROLLBACK`) }()
	return fn()
}

// tightenMode strips group/other permission bits on existing recall-owned paths
// when upgrading from older builds that created 0755/0644 paths.
func tightenMode(path string, want os.FileMode) error {
	fi, err := os.Stat(path)
	if err != nil {
		return err
	}
	if fi.Mode().Perm()&0o077 != 0 {
		return os.Chmod(path, want)
	}
	return nil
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

// --- counts & model status --------------------------------------------------

func (s *Store) Counts() (files, chunks int, err error) {
	if err = s.db.QueryRow(`SELECT COUNT(*) FROM files`).Scan(&files); err != nil {
		return 0, 0, err
	}
	err = s.db.QueryRow(`SELECT COUNT(*) FROM chunks`).Scan(&chunks)
	return
}

// ModelCounts reports how many files are indexed under each embedding model —
// the answer to "how is the data currently indexed?".
func (s *Store) ModelCounts() (map[string]int, error) {
	return s.ModelCountsWithOptions(true)
}

func (s *Store) ModelCountsWithOptions(includeExec bool) (map[string]int, error) {
	where := ""
	if !includeExec {
		where = " AND mode <> 'exec'"
	}
	rows, err := s.db.Query(`SELECT COALESCE(NULLIF(embed_model,''),'(unknown)'), COUNT(*)
		FROM files WHERE 1` + where + ` GROUP BY 1 ORDER BY 2 DESC`)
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

// FilesNotOnModel counts interactive files that lack a complete set of vectors for model.
func (s *Store) FilesNotOnModel(model string) (int, error) {
	var n int
	err := s.db.QueryRow(`SELECT COUNT(*) FROM files WHERE mode <> 'exec' AND COALESCE(embed_model,'') <> ?`, model).Scan(&n)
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
