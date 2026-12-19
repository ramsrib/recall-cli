package store

import (
	"path/filepath"
	"reflect"
	"slices"
	"testing"
)

func addSession(t *testing.T, st *Store, r SessionRow, summary string) {
	t.Helper()
	if err := st.UpsertSession(r); err != nil {
		t.Fatal(err)
	}
	if summary != "" {
		if err := st.SetSummary(r.Source, r.SessionID, 1, "m", summary, 1); err != nil {
			t.Fatal(err)
		}
	}
}

// summaryIDs searches both ways and checks that they agree on the sessions.
func summaryIDs(t *testing.T, st *Store, match string, f Filter) []string {
	t.Helper()
	rows, err := st.LexicalSummaries(match, f, 10)
	if err != nil {
		t.Fatalf("%s: %v", match, err)
	}
	hits, err := st.SummarySessionsMatching(match, f)
	if err != nil {
		t.Fatalf("%s: %v", match, err)
	}
	ids := []string{}
	for _, r := range rows {
		ids = append(ids, r.SessionID)
		if hit, ok := hits[r.Source+"\x00"+r.SessionID][r.Path]; !ok || hit.Row.ID != r.ID || hit.Score != r.LexScore {
			t.Errorf("%s: --all hit for %s = %+v, want %+v", match, r.SessionID, hit, r)
		}
	}
	if len(hits) != len(rows) {
		t.Errorf("%s: %d sessions for --all, %d otherwise", match, len(hits), len(rows))
	}
	slices.Sort(ids)
	return ids
}

func checkSummariesFTSIntegrity(t *testing.T, st *Store) {
	t.Helper()
	for _, q := range []string{
		`INSERT INTO summaries_fts(summaries_fts) VALUES('integrity-check')`,
		// rank=1 also compares the index with the summaries table.
		`INSERT INTO summaries_fts(summaries_fts, rank) VALUES('integrity-check', 1)`,
	} {
		if _, err := st.db.Exec(q); err != nil {
			t.Fatalf("summary index out of sync with summaries: %v (%s)", err, q)
		}
	}
}

func TestSummariesFTSFollowsSummaries(t *testing.T) {
	st := openFixture(t, filepath.Join(t.TempDir(), "index.db"))
	if got := summaryIDs(t, st, "dahlia", Filter{}); len(got) != 0 {
		t.Fatalf("empty index matched %v", got)
	}
	addSession(t, st, SessionRow{Path: "/a", Source: "claude", SessionID: "a", Project: "/p/x",
		Title: "Title A", Mode: "interactive", LastTs: 42}, "Gist: renaming the dahlias")
	addSession(t, st, SessionRow{Path: "/b", Source: "codex", SessionID: "b"}, "Gist: peony pruning")
	addSession(t, st, SessionRow{Path: "/c", Source: "codex", SessionID: "c"}, "Gist: orchid repotting")

	rows, err := st.LexicalSummaries("rename AND dahlia", Filter{}, 10)
	if err != nil || len(rows) != 1 {
		t.Fatalf("stemmed summary match = %+v (%v)", rows, err)
	}
	r := rows[0]
	if r.ID >= 0 || r.LexScore <= 0 {
		t.Errorf("want a negative ID and a positive score: %+v", r)
	}
	r.ID, r.LexScore = 0, 0
	want := Row{Source: "claude", SessionID: "a", Project: "/p/x", Title: "Title A", Role: "summary",
		Text: "Gist: renaming the dahlias", Mode: "interactive", Path: "/a", Ts: 42}
	if !reflect.DeepEqual(r, want) {
		t.Errorf("row = %+v, want %+v", r, want)
	}
	if rows, err := st.LexicalSummaries("gist", Filter{}, 2); err != nil || len(rows) != 2 {
		t.Errorf("limit 2 returned %d rows (%v)", len(rows), err)
	}

	if err := st.SetSummary("claude", "a", 2, "m", "Gist: planting tulips", 2); err != nil {
		t.Fatal(err)
	}
	if got := summaryIDs(t, st, "dahlia", Filter{}); len(got) != 0 {
		t.Errorf("overwritten summary still matches: %v", got)
	}
	if got := summaryIDs(t, st, "tulip", Filter{}); !slices.Equal(got, []string{"a"}) {
		t.Errorf("new summary text = %v", got)
	}
	checkSummariesFTSIntegrity(t, st)

	if _, err := st.db.Exec(`DELETE FROM summaries WHERE session_id='b'`); err != nil {
		t.Fatal(err)
	}
	if got := summaryIDs(t, st, "peony", Filter{}); len(got) != 0 {
		t.Errorf("deleted summary still matches: %v", got)
	}
	// summaries has no INTEGER PRIMARY KEY, so check that filling the gap left
	// by the delete doesn't point the index at another session's summary.
	if _, err := st.db.Exec(`VACUUM`); err != nil {
		t.Fatal(err)
	}
	if got := summaryIDs(t, st, "orchid", Filter{}); !slices.Equal(got, []string{"c"}) {
		t.Errorf("after VACUUM = %v", got)
	}
	checkSummariesFTSIntegrity(t, st)
}

func TestSummaryFilters(t *testing.T) {
	st := openFixture(t, filepath.Join(t.TempDir(), "index.db"))
	for _, r := range []SessionRow{
		{SessionID: "old", Source: "claude", Project: "/p/garden", Mode: "interactive", LastTs: 100},
		{SessionID: "new", Source: "claude", Project: "/p/kitchen", Mode: "interactive", LastTs: 200},
		{SessionID: "exec", Source: "codex", Project: "/p/garden", Mode: "exec", LastTs: 200},
		{SessionID: "codex", Source: "codex", Project: "/p/garden", LastTs: 100},
	} {
		r.Path = "/" + r.SessionID
		addSession(t, st, r, "dahlia")
	}
	// Without a registry row there is no transcript to show.
	if err := st.SetSummary("claude", "unregistered", 1, "m", "dahlia", 1); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		f    Filter
		want []string
	}{
		{"none", Filter{}, []string{"codex", "exec", "new", "old"}},
		{"source", Filter{Source: "claude"}, []string{"new", "old"}},
		{"project", Filter{Project: "garden"}, []string{"codex", "exec", "old"}},
		{"since", Filter{Since: 150}, []string{"exec", "new"}},
		{"exclude exec", Filter{ExcludeExec: true}, []string{"codex", "new", "old"}},
		{"exclude caller", Filter{ExcludeSessions: []SessionRef{{Source: "claude", SessionID: "old"}}}, []string{"codex", "exec", "new"}},
		{"caller ID is for claude only", Filter{ExcludeSessions: []SessionRef{{Source: "claude", SessionID: "codex"}}}, []string{"codex", "exec", "new", "old"}},
		{"all", Filter{Source: "claude", Project: "kitchen", Since: 150, ExcludeExec: true, ExcludeSessions: []SessionRef{{Source: "claude", SessionID: "old"}}}, []string{"new"}},
	} {
		if got := summaryIDs(t, st, "dahlia", tc.f); !slices.Equal(got, tc.want) {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestSummaryReturnsEveryTranscriptNewestFirst(t *testing.T) {
	st := openFixture(t, filepath.Join(t.TempDir(), "index.db"))
	for _, r := range []SessionRow{
		{Path: "/older", Mode: "interactive", LastTs: 100},
		{Path: "/newer-b", Mode: "interactive", LastTs: 200},
		{Path: "/newer-a", Mode: "interactive", LastTs: 200},
		{Path: "/newest-exec", Mode: "exec", LastTs: 300},
	} {
		r.Source, r.SessionID = "claude", "same"
		addSession(t, st, r, "dahlia")
	}
	for _, tc := range []struct {
		f    Filter
		want []string
	}{
		{Filter{}, []string{"/newest-exec", "/newer-a", "/newer-b", "/older"}},
		{Filter{ExcludeExec: true}, []string{"/newer-a", "/newer-b", "/older"}},
	} {
		rows, err := st.LexicalSummaries("dahlia", tc.f, 10)
		if err != nil {
			t.Fatal(err)
		}
		var got []string
		for _, r := range rows {
			got = append(got, r.Path)
		}
		if !slices.Equal(got, tc.want) {
			t.Errorf("%+v: %v, want %v", tc.f, got, tc.want)
		}
		hits, err := st.SummarySessionsMatching("dahlia", tc.f)
		if err != nil {
			t.Fatal(err)
		}
		copies := hits["claude\x00same"]
		if len(copies) != len(tc.want) {
			t.Errorf("%+v: --all hits %+v, want %v", tc.f, copies, tc.want)
		}
		for i := 1; i < len(tc.want); i++ {
			a, b := copies[tc.want[i-1]], copies[tc.want[i]]
			if !a.BetterThan(b) || b.BetterThan(a) {
				t.Errorf("%s should win the tie with %s", a.Row.Path, b.Row.Path)
			}
		}
	}
}

func TestExistingSummariesAreIndexedOnceTheDatabaseIsFree(t *testing.T) {
	path := filepath.Join(t.TempDir(), "index.db")
	st := openFixture(t, path)
	// Rewind to a database from before summaries were searchable.
	for _, q := range []string{
		`DROP TRIGGER summaries_ai`, `DROP TRIGGER summaries_ad`, `DROP TRIGGER summaries_au`,
		`DROP TABLE summaries_fts`, `DELETE FROM meta WHERE key='summaries_fts_v1'`,
	} {
		if _, err := st.db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	addSession(t, st, SessionRow{Path: "/a", Source: "claude", SessionID: "a"}, "renaming dahlias")
	addSession(t, st, SessionRow{Path: "/b", Source: "claude", SessionID: "b"}, "pruning peonies")

	openWhileLocked := func() *Store {
		t.Helper()
		tx, err := st.db.Begin()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { tx.Rollback() })
		db, err := openDatabase(path, "_txlock=immediate&_pragma=busy_timeout%3D50")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { db.Close() })
		busy := &Store{db: db}
		if err := busy.init(); err != nil {
			t.Fatalf("open while another process writes: %v", err)
		}
		if err := tx.Rollback(); err != nil {
			t.Fatal(err)
		}
		return busy
	}

	busy := openWhileLocked()
	if rows, err := busy.LexicalSummaries("dahlia", Filter{}, 10); rows != nil || err != nil {
		t.Errorf("without an index: %+v, %v, want nil, nil", rows, err)
	}
	if got := summaryIDs(t, busy, "dahlia", Filter{}); len(got) != 0 {
		t.Errorf("without an index: %v", got)
	}

	upgraded := openFixture(t, path)
	if got := summaryIDs(t, upgraded, "dahlia", Filter{}); !slices.Equal(got, []string{"a"}) {
		t.Errorf("after the upgrade = %v", got)
	}
	if v, err := upgraded.GetMeta("summaries_fts_v1"); err != nil || v != "1" {
		t.Errorf("marker = %q (%v)", v, err)
	}
	checkSummariesFTSIntegrity(t, upgraded)

	// Once upgraded, opening and searching need no write lock.
	if got := summaryIDs(t, openWhileLocked(), "peony", Filter{}); !slices.Equal(got, []string{"b"}) {
		t.Errorf("upgraded index opened during a write = %v", got)
	}

	// An index whose backfill was never recorded is rebuilt.
	for _, q := range []string{
		`INSERT INTO summaries_fts(summaries_fts) VALUES('delete-all')`,
		`DELETE FROM meta WHERE key='summaries_fts_v1'`,
	} {
		if _, err := upgraded.db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	if got := summaryIDs(t, openFixture(t, path), "dahlia", Filter{}); !slices.Equal(got, []string{"a"}) {
		t.Errorf("after redoing the backfill = %v", got)
	}
}
