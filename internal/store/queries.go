package store

import "encoding/json"

// QueryLog is one recorded search. TopSessions holds "source/session_id"
// strings, best match first.
type QueryLog struct {
	Ts          int64    `json:"ts"`
	Query       string   `json:"query"`
	Mode        string   `json:"mode"`
	Source      string   `json:"source,omitempty"`
	Project     string   `json:"project,omitempty"`
	Since       int64    `json:"since,omitempty"`
	Limit       int      `json:"limit"`
	Model       string   `json:"model,omitempty"`
	NResults    int      `json:"n_results"`
	TopSessions []string `json:"top_sessions,omitempty"`
	DurationMs  int64    `json:"duration_ms"`
}

// LogQuery records one search. Called best-effort; a logging error must never
// fail the search, so callers should only warn on the returned error.
func (s *Store) LogQuery(q QueryLog) error {
	topSessions := q.TopSessions
	if topSessions == nil {
		topSessions = []string{}
	}
	top, _ := json.Marshal(topSessions)
	_, err := s.db.Exec(`INSERT INTO queries
		(ts, query, mode, source, project, since, lim, model, n_results, top_sessions, duration_ms)
		VALUES(?,?,?,?,?,?,?,?,?,?,?)`,
		q.Ts, q.Query, q.Mode, q.Source, q.Project, q.Since, q.Limit, q.Model,
		q.NResults, string(top), q.DurationMs)
	return err
}

// RecentQueries returns the most recent logged searches, newest first.
func (s *Store) RecentQueries(limit int) ([]QueryLog, error) {
	rows, err := s.db.Query(`SELECT ts, query, mode, COALESCE(source,''), COALESCE(project,''),
		COALESCE(since,0), COALESCE(lim,0), COALESCE(model,''), n_results,
		COALESCE(top_sessions,''), COALESCE(duration_ms,0)
		FROM queries ORDER BY ts DESC, id DESC LIMIT ?`, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []QueryLog{}
	for rows.Next() {
		var q QueryLog
		var top string
		if err := rows.Scan(&q.Ts, &q.Query, &q.Mode, &q.Source, &q.Project, &q.Since,
			&q.Limit, &q.Model, &q.NResults, &top, &q.DurationMs); err != nil {
			return nil, err
		}
		if top != "" {
			_ = json.Unmarshal([]byte(top), &q.TopSessions)
		}
		out = append(out, q)
	}
	return out, rows.Err()
}
