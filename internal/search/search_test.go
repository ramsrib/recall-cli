package search

import (
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ramsrib/recall-cli/internal/store"
)

func TestSessionFilterPrefersStoredModeAndChecksExistence(t *testing.T) {
	path := filepath.Join(t.TempDir(), "session.jsonl")
	if err := os.WriteFile(path, []byte("{\"entrypoint\":\"sdk\"}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	row := store.Row{Path: path, Source: "claude", Mode: "interactive"}
	keep := sessionFilter(store.Filter{ExcludeExec: true})
	if !keep(row) {
		t.Fatal("stored interactive mode should win over the exec header on disk")
	}
	row.Mode = ""
	if keep(row) {
		t.Fatal("empty stored mode should fall back to the exec header on disk")
	}
	if err := os.WriteFile(path, []byte("{\"entrypoint\":\"cli\"}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	row.Mode = "exec"
	if keep(row) || !sessionFilter(store.Filter{})(row) {
		t.Fatal("stored exec mode should control visibility regardless of the interactive header")
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if sessionFilter(store.Filter{})(row) {
		t.Fatal("including exec should still require an existing transcript")
	}
}

func TestAllChecksPathsOnlyForSessionsMatchingEveryTerm(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	st, err := store.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	u := store.FileUpdate{Path: "/fixture.jsonl", Source: "claude", Chunks: []store.Chunk{
		{Source: "claude", SessionID: "survivor", Text: "common rare", Title: "Survivor"},
	}}
	for i := range 1500 {
		u.Chunks = append(u.Chunks, store.Chunk{
			Source: "claude", SessionID: fmt.Sprintf("common-%d", i), Text: "common",
		})
	}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	checks := 0
	hits, err := runAll(st, "common rare", store.Filter{ExcludeExec: true}, 10, func(r store.Row) bool {
		checks++
		if r.SessionID != "survivor" {
			t.Errorf("filesystem check for non-survivor %q", r.SessionID)
		}
		return true
	})
	if err != nil || len(hits) != 1 || hits[0].SessionID != "survivor" || checks == 0 {
		t.Fatalf("intersection results = %+v, checks = %d, err = %v", hits, checks, err)
	}
}

func lexicalSessions(st *store.Store, query string, f store.Filter, want int, keep func(store.Row) bool) ([]session, error) {
	hits, err := lexicalChunks(st, query, f, want, keep)
	if err != nil {
		return nil, err
	}
	return rankSessions(hits), nil
}

// cosine is the plain reference that cosineBytes must match.
func cosine(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return float32(dot / (math.Sqrt(na) * math.Sqrt(nb)))
}

func TestFuseChunks(t *testing.T) {
	sem := func(id int64, session string, ts int64, score float64) semHit {
		return semHit{id: id, ts: ts, source: "claude", sessionID: session, score: score}
	}
	lex := func(id int64, session string, ts int64, tier matchTier) chunkHit {
		// A path marks the row as coming from the lexical side, already hydrated.
		return chunkHit{row: &store.Row{ID: id, Source: "claude", SessionID: session, Ts: ts, Path: "/lex"}, tier: tier}
	}
	rr := func(rank int) float64 { return 1 / (rrfK + float64(rank)) }
	type want struct {
		session string
		id      int64
		score   float64
		tier    matchTier
		lexical bool // represented by the lexical row
	}
	for _, tc := range []struct {
		name string
		sem  []semHit
		lex  []chunkHit
		want []want
	}{
		{
			name: "same-chunk agreement beats agreement across chunks",
			sem:  []semHit{sem(1, "across", 1, 0.9), sem(2, "same", 1, 0.8)},
			lex:  []chunkHit{lex(3, "across", 1, relaxedMatch), lex(2, "same", 1, relaxedMatch)},
			want: []want{
				{"same", 2, rr(2) + rr(2), relaxedMatch, true},
				{"across", 3, rr(1) + 0.15*rr(1), relaxedMatch, true},
			},
		},
		{
			name: "the cross-chunk boost uses the session's best semantic rank",
			sem:  []semHit{sem(1, "s", 1, 0.9), sem(2, "s", 1, 0.8)},
			lex:  []chunkHit{lex(3, "s", 1, strictMatch)},
			want: []want{{"s", 3, 1.15*rr(1) + 0.15*rr(1), strictMatch, true}},
		},
		{
			name: "a negative cosine earns nothing",
			sem:  []semHit{sem(1, "both", 1, -0.1), sem(2, "sem-only", 1, -0.2)},
			lex:  []chunkHit{lex(1, "both", 1, relaxedMatch), lex(3, "both", 1, relaxedMatch)},
			want: []want{{"both", 1, rr(1), relaxedMatch, true}},
		},
		{
			name: "chunks without embeddings rank on text alone",
			lex:  []chunkHit{lex(1, "a", 1, strictMatch), lex(2, "b", 1, relaxedMatch)},
			want: []want{{"a", 1, 1.15 * rr(1), strictMatch, true}, {"b", 2, rr(2), relaxedMatch, true}},
		},
		{
			name: "no lexical hits keeps the semantic order",
			sem:  []semHit{sem(2, "a", 1, 0.9), sem(1, "b", 1, 0)},
			want: []want{{"a", 2, rr(1), relaxedMatch, false}, {"b", 1, rr(2), relaxedMatch, false}},
		},
		{
			name: "a summary gets the larger boost, and none without a semantic hit",
			sem:  []semHit{sem(1, "matched", 1, 0.9)},
			lex:  []chunkHit{lex(-1, "unmatched", 1, relaxedMatch), lex(-2, "matched", 1, relaxedMatch)},
			want: []want{
				{"matched", -2, rr(2) + 0.35*rr(1), relaxedMatch, true},
				{"unmatched", -1, rr(1), relaxedMatch, true},
			},
		},
		{
			name: "an exact match beats the top semantic chunk with scattered words",
			sem:  []semHit{sem(1, "scattered", 1, 0.99)},
			lex:  []chunkHit{lex(2, "exact", 1, exactMatch), lex(1, "scattered", 1, strictMatch)},
			want: []want{
				{"exact", 2, 2.2 * rr(1), exactMatch, true},
				{"scattered", 1, rr(1) + 1.15*rr(2), strictMatch, true},
			},
		},
		{
			name: "a session scores its best chunk, not their sum",
			sem:  []semHit{sem(1, "focused", 1, 0.9), sem(2, "mega", 1, 0.8), sem(3, "mega", 1, 0.7), sem(4, "mega", 1, 0.6)},
			want: []want{{"focused", 1, rr(1), relaxedMatch, false}, {"mega", 2, rr(2), relaxedMatch, false}},
		},
		{
			name: "the agreeing chunk represents its session over a better semantic one",
			sem:  []semHit{sem(1, "s", 1, 0.9), sem(2, "s", 2, 0.8)},
			lex:  []chunkHit{lex(2, "s", 2, relaxedMatch)},
			want: []want{{"s", 2, rr(2) + rr(1), relaxedMatch, true}},
		},
		{
			name: "an ID reused by another session is never merged",
			sem:  []semHit{sem(7, "old", 1, 0.9)},
			lex:  []chunkHit{lex(7, "new", 1, strictMatch)},
			want: []want{{"new", 7, 1.15 * rr(1), strictMatch, true}, {"old", 7, rr(1), relaxedMatch, false}},
		},
		{
			name: "an ID reused in the same session at another time is never merged",
			sem:  []semHit{sem(7, "s", 1, 0.9)},
			lex:  []chunkHit{lex(7, "s", 2, relaxedMatch)},
			want: []want{{"s", 7, rr(1) + 0.15*rr(1), relaxedMatch, true}},
		},
		{
			name: "a reused ID still gets its own session's semantic boost",
			sem:  []semHit{sem(7, "old", 1, 0.9), sem(8, "new", 1, 0.8)},
			lex:  []chunkHit{lex(7, "new", 1, relaxedMatch)},
			want: []want{{"new", 7, rr(1) + 0.15*rr(2), relaxedMatch, true}, {"old", 7, rr(1), relaxedMatch, false}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := fuseChunks(tc.sem, tc.lex)
			if len(got) != len(tc.want) {
				t.Fatalf("got %d sessions %+v, want %+v", len(got), got, tc.want)
			}
			for i, w := range tc.want {
				g := got[i]
				if g.key != "claude\x00"+w.session || sessionKey(g.best) != g.key || g.best.ID != w.id ||
					math.Abs(g.score-w.score) > 1e-12 || g.tier != w.tier || (g.best.Path != "") != w.lexical {
					t.Errorf("session %d = %+v (chunk %+v), want %+v", i, g, *g.best, w)
				}
			}
		})
	}
}

func TestSessionScoreUsesMaxChunk(t *testing.T) {
	hit := func(id int64, session string, score float64, tier matchTier) chunkHit {
		return chunkHit{row: &store.Row{ID: id, SessionID: session}, score: score, tier: tier}
	}
	got := rankSessions([]chunkHit{
		hit(1, "single", 0.80, relaxedMatch), hit(2, "deep", 0.5, relaxedMatch), hit(3, "deep", 0.79, relaxedMatch), hit(4, "deep", 0.6, relaxedMatch),
		hit(5, "deep", 0.4, relaxedMatch), hit(6, "negative", -0.2, relaxedMatch), hit(7, "negative", -0.5, relaxedMatch), hit(8, "strict", 0.2, strictMatch),
		// The exact chunk leads its session even with a better-scoring strict one.
		hit(9, "exact", 0.9, strictMatch), hit(10, "exact", 0.1, exactMatch),
	})
	var order []int64
	for _, s := range got {
		order = append(order, s.best.ID)
	}
	if fmt.Sprint(order) != "[10 8 1 3 6]" || math.Abs(got[2].score-0.80) > 1e-9 || got[4].score != -0.2 {
		t.Fatalf("order %v, sessions %+v", order, got)
	}
}

func TestExactPathLiteralBeatsPorterStem(t *testing.T) {
	st, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	if err := st.ReplaceFile(store.FileUpdate{
		Path: "/s1", Source: "claude",
		Chunks: []store.Chunk{
			{Source: "claude", SessionID: "s1", Text: "local/bin/retry"},
			{Source: "claude", SessionID: "s1", Text: "details about running the local/bin/retries helper script in production"},
		},
	}, false); err != nil {
		t.Fatal(err)
	}
	if err := st.ReplaceFile(store.FileUpdate{
		Path: "/s2", Source: "claude",
		Chunks: []store.Chunk{{Source: "claude", SessionID: "s2", Text: "local/bin/retry"}},
	}, false); err != nil {
		t.Fatal(err)
	}
	got, err := lexicalSessions(st, "local/bin/retries", store.Filter{}, 10, func(store.Row) bool { return true })
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].best.SessionID != "s1" || got[0].tier != exactMatch || !strings.Contains(got[0].best.Text, "local/bin/retries") {
		t.Fatalf("literal exact path should lead and supply representative chunk: %+v", got)
	}
	if got[1].tier >= exactMatch {
		t.Fatalf("Porter-stemmed hit should be demoted below exactMatch: %+v", got[1])
	}
}

func TestStemmedPathHitNeedsTheRestOfTheQuery(t *testing.T) {
	st, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	for id, text := range map[string]string{
		"path-only": "local/bin/retry",
		"all-terms": "the nginx reload script moved out of local storage, so its retries now live in the shared bin directory",
	} {
		if err := st.ReplaceFile(store.FileUpdate{Path: "/" + id, Source: "claude",
			Chunks: []store.Chunk{{Source: "claude", SessionID: id, Text: text}}}, false); err != nil {
			t.Fatal(err)
		}
	}
	got, err := lexicalSessions(st, "local/bin/retries nginx", store.Filter{}, 10, func(store.Row) bool { return true })
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].best.SessionID != "all-terms" || got[0].tier != strictMatch || got[1].tier != relaxedMatch {
		t.Fatalf("a chunk with every term should beat a stemmed path alone: %+v", got)
	}
}

func TestSummariesCountAsLexicalEvidence(t *testing.T) {
	st, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	add := func(id, text, summary string) {
		t.Helper()
		path := "/" + id
		if err := st.ReplaceFile(store.FileUpdate{Path: path, Source: "claude",
			Chunks: []store.Chunk{{Source: "claude", SessionID: id, Text: text}}}, false); err != nil {
			t.Fatal(err)
		}
		if err := st.UpsertSession(store.SessionRow{Path: path, Source: "claude", SessionID: id}); err != nil {
			t.Fatal(err)
		}
		if summary != "" {
			if err := st.SetSummary("claude", id, 1, "m", summary, 1); err != nil {
				t.Fatal(err)
			}
		}
	}
	add("literal", "peony", "Gist: fixed local/bin/retries for good")
	add("stemmed", "peony", "Gist: fixed local/bin/retry for good")
	add("chunk-only", "dahlia", "")
	add("split", "dahlia", "Gist: orchid")
	add("gone", "dahlia orchid", "Gist: local/bin/retries orchid")
	keep := func(r store.Row) bool { return r.SessionID != "gone" }

	got, err := lexicalSessions(st, "local/bin/retries", store.Filter{}, 10, keep)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].best.SessionID != "literal" || got[0].tier != exactMatch || got[0].best.Role != "summary" ||
		got[1].best.SessionID != "stemmed" || got[1].tier != strictMatch {
		t.Fatalf("only the literal path in a summary is an exact match: %+v", got)
	}

	// One term is only in the session's chunk and the other only in its summary.
	hits, err := runAll(st, "dahlia orchid", store.Filter{}, 10, keep)
	if err != nil || len(hits) != 1 || hits[0].SessionID != "split" {
		t.Fatalf("--all across a chunk and a summary = %+v (%v)", hits, err)
	}
	hits, err = runAll(st, "local/bin/retries", store.Filter{}, 10, keep)
	if err != nil || len(hits) != 2 || hits[0].Role != "summary" {
		t.Fatalf("--all within summaries = %+v (%v)", hits, err)
	}
	hits, err = runAll(st, "dahlia orchid", store.Filter{Source: "codex"}, 10, keep)
	if err != nil || len(hits) != 0 {
		t.Fatalf("--all must filter summaries: %+v (%v)", hits, err)
	}
}

func addSummary(t *testing.T, st *store.Store, id, summary string, paths ...string) {
	t.Helper()
	for i, path := range paths { // newest first
		if err := st.UpsertSession(store.SessionRow{Path: path, Source: "claude", SessionID: id, LastTs: int64(100 - i)}); err != nil {
			t.Fatal(err)
		}
	}
	if err := st.SetSummary("claude", id, 1, "m", summary, 1); err != nil {
		t.Fatal(err)
	}
}

func TestSummaryFallsBackToNewestLiveCopy(t *testing.T) {
	st, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	addSummary(t, st, "same", "Gist: dahlia", "/gone", "/live", "/older")
	keep := func(r store.Row) bool { return r.Path != "/gone" }

	got, err := lexicalSessions(st, "dahlia", store.Filter{}, 10, keep)
	if err != nil || len(got) != 1 || got[0].best.Path != "/live" {
		t.Errorf("want the newest live copy: %+v (%v)", got, err)
	} else if got[0].score != got[0].best.LexScore {
		t.Errorf("copies of one summary must count once: %v, want %v", got[0].score, got[0].best.LexScore)
	}
	for range 20 { // the copies tie, so map order must not decide
		hits, err := runAll(st, "dahlia", store.Filter{}, 10, keep)
		if err != nil || len(hits) != 1 || hits[0].Path != "/live" {
			t.Fatalf("--all wants the newest live copy: %+v (%v)", hits, err)
		}
	}
}

func TestSummaryWindowGrowsPastWeakOrDeletedRows(t *testing.T) {
	for _, crowd := range []struct{ name, summary string }{
		{"stemmed", "local/bin/retry"},
		{"deleted", "local/bin/retries"},
	} {
		t.Run(crowd.name, func(t *testing.T) {
			st, err := store.Open(":memory:")
			if err != nil {
				t.Fatal(err)
			}
			defer st.Close()
			for i := range 300 {
				id := fmt.Sprintf("%s-%d", crowd.name, i)
				addSummary(t, st, id, crowd.summary, "/"+id)
			}
			addSummary(t, st, "literal", "a longer summary, so it ranks last, about local/bin/retries", "/literal")
			got, err := lexicalSessions(st, "local/bin/retries", store.Filter{}, 10, func(r store.Row) bool {
				return !strings.HasPrefix(r.SessionID, "deleted-")
			})
			if err != nil || len(got) == 0 || got[0].best.SessionID != "literal" || got[0].tier != exactMatch {
				t.Fatalf("the live literal match at row 301 should lead %d sessions (%v)", len(got), err)
			}
		})
	}
}

func TestLiveSummariesDoNotCutChunkSearchShort(t *testing.T) {
	st, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	gone := store.FileUpdate{Path: "/gone", Source: "claude"}
	for range 300 {
		gone.Chunks = append(gone.Chunks, store.Chunk{Source: "claude", SessionID: "gone", Text: "dahlia"})
	}
	live := store.FileUpdate{Path: "/live", Source: "claude", Chunks: []store.Chunk{
		{Source: "claude", SessionID: "live", Text: "a longer chunk about a dahlia"}}}
	for _, u := range []store.FileUpdate{gone, live} {
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
	}
	addSummary(t, st, "summarized", "dahlia", "/summarized")
	got, err := lexicalSessions(st, "dahlia", store.Filter{}, 1, func(r store.Row) bool { return r.Path != "/gone" })
	if err != nil || len(got) != 2 {
		t.Fatalf("want the live chunk behind the deleted rows as well as the summary: %+v (%v)", got, err)
	}
}

// jsonKeys returns the sorted keys of v's serialized object.
func jsonKeys(t *testing.T, v any) []string {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	var object map[string]json.RawMessage
	if err := json.Unmarshal(data, &object); err != nil {
		t.Fatal(err)
	}
	return slices.Sorted(maps.Keys(object))
}

func TestResultJSONKeys(t *testing.T) {
	want := []string{"path", "project", "role", "score", "session_id", "snippet", "source", "title", "ts"}
	if got := jsonKeys(t, Result{}); !slices.Equal(got, want) {
		t.Fatalf("search result keys = %v, want %v; clients read these snake_case names", got, want)
	}
}

func TestRunRejectsUnknownMode(t *testing.T) {
	st, err := store.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	if _, err := Run(st, nil, "hello", Mode("bogus"), store.Filter{}, 10, nil); err == nil {
		t.Fatal("expected error for unknown search mode")
	}
}

func TestRunSupportsLimitAboveRerankWindow(t *testing.T) {
	dir := t.TempDir()
	st, err := store.Open(filepath.Join(dir, "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	for i := range 60 {
		id := fmt.Sprintf("sess-%02d", i)
		path := filepath.Join(dir, id+".jsonl")
		if err := os.WriteFile(path, []byte("{}\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := st.ReplaceFile(store.FileUpdate{
			Path: path, Source: "claude",
			Chunks: []store.Chunk{{Source: "claude", SessionID: id, Title: id, Text: "hibiscus topic"}},
		}, false); err != nil {
			t.Fatal(err)
		}
		if err := st.UpsertSession(store.SessionRow{
			Path: path, Source: "claude", SessionID: id, Title: id, Mode: "interactive",
		}); err != nil {
			t.Fatal(err)
		}
	}

	hits, err := Run(st, nil, "hibiscus", ModeLexical, store.Filter{ExcludeExec: true}, 60, nil)
	if err != nil || len(hits) != 60 {
		t.Fatalf("got %d hits (err=%v), want 60", len(hits), err)
	}
}

type reverseReranker struct{}

func (reverseReranker) Rerank(_ string, rows []store.Row) ([]store.Row, []float64, error) {
	out := slices.Clone(rows)
	slices.Reverse(out)
	scores := make([]float64, len(out))
	for i := range scores {
		scores[i] = float64(len(out)-i) * 10
	}
	return out, scores, nil
}

func TestCustomRerankerReordersResults(t *testing.T) {
	dir := t.TempDir()
	st, err := store.Open(filepath.Join(dir, "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	for _, id := range []string{"first", "second"} {
		path := filepath.Join(dir, id+".jsonl")
		if err := os.WriteFile(path, []byte("{}\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := st.ReplaceFile(store.FileUpdate{
			Path: path, Source: "claude",
			Chunks: []store.Chunk{{Source: "claude", SessionID: id, Title: id, Text: "camellia"}},
		}, false); err != nil {
			t.Fatal(err)
		}
	}
	base, err := Run(st, nil, "camellia", ModeLexical, store.Filter{}, 10, nil)
	if err != nil || len(base) != 2 {
		t.Fatalf("base = %+v (%v)", base, err)
	}
	reranked, err := Run(st, nil, "camellia", ModeLexical, store.Filter{}, 10, reverseReranker{})
	if err != nil || len(reranked) != 2 || reranked[0].SessionID != base[1].SessionID || reranked[0].Score != 20 {
		t.Fatalf("reranked = %+v (%v)", reranked, err)
	}
}

func TestLimitKeepsTheNewestOfManyTies(t *testing.T) {
	st, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	// More equal matches than the first fetch window holds, newest last.
	const n = 320
	chunks := make([]store.Chunk, n)
	for i := range chunks {
		chunks[i] = store.Chunk{Source: "claude", SessionID: fmt.Sprint(i + 1), Ts: int64(i + 1), Text: "run the nightly heliotrope report"}
	}
	if err := st.ReplaceFile(store.FileUpdate{Path: "/ties", Source: "claude", Chunks: chunks}, false); err != nil {
		t.Fatal(err)
	}
	for _, want := range []int{1, n} {
		got, err := lexicalSessions(st, "heliotrope", store.Filter{}, want, func(store.Row) bool { return true })
		if err != nil {
			t.Fatal(err)
		}
		if len(got) < want || got[0].best.SessionID != fmt.Sprint(n) {
			t.Errorf("limit %d: %d sessions, first %+v, want session %d", want, len(got), got[0].best, n)
		}
	}
}
