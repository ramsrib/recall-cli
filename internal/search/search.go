// Package search ranks sessions by the semantic similarity of their chunks,
// full-text BM25, or a reciprocal-rank fusion of both.
//
// Reranker hook: Run accepts an optional Reranker. After fusion produces the
// top candidates, a cross-encoder reranker (e.g. bge-reranker-v2-m3 served
// locally) can reorder them for higher precision. Identity keeps retrieval order,
// and RRFBlendReranker blends another reranker's order with it.
package search

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/ramsrib/recall-cli/internal/adapter"
	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/store"
)

// sessionFilter caches transcript existence and any mode fallback lookup.
func sessionFilter(f store.Filter) func(store.Row) bool {
	check := adapter.TranscriptStateChecker()
	type state struct {
		live     bool
		snapMode string
	}
	checkedPaths := map[string]state{}
	legacyModes := map[string]string{}
	return func(r store.Row) bool {
		st, ok := checkedPaths[r.Path]
		if !ok {
			live, snapMode := check(r.Path, r.Source)
			st = state{live: live, snapMode: snapMode}
			checkedPaths[r.Path] = st
		}
		if !st.live || !f.ExcludeExec {
			return st.live
		}
		if st.snapMode != "" {
			return st.snapMode != "exec"
		}
		mode := r.Mode
		if mode == "" {
			var checked bool
			mode, checked = legacyModes[r.Path]
			if !checked {
				mode = adapter.Mode(r.Path, r.Source)
				legacyModes[r.Path] = mode
			}
		}
		return mode != "exec"
	}
}

// QueryEmbeddingError allows the CLI to retry hybrid as lexical when only the
// embedding request failed.
type QueryEmbeddingError struct{ Err error }

func (e *QueryEmbeddingError) Error() string { return e.Err.Error() }

func (e *QueryEmbeddingError) Unwrap() error { return e.Err }

type Mode string

const (
	ModeHybrid   Mode = "hybrid"
	ModeSemantic Mode = "semantic"
	ModeLexical  Mode = "lexical"
)

// ValidMode reports whether m is a supported search mode.
func ValidMode(m Mode) bool {
	return m == ModeHybrid || m == ModeSemantic || m == ModeLexical
}

// Result is one session hit for display.
type Result struct {
	Source    string  `json:"source"`
	SessionID string  `json:"session_id"`
	Project   string  `json:"project"`
	Title     string  `json:"title"`
	Role      string  `json:"role"`
	Ts        int64   `json:"ts"`
	Path      string  `json:"path"` // transcript file on disk
	Score     float64 `json:"score"`
	Snippet   string  `json:"snippet"`
}

// Reranker reorders candidate rows for a query. Scores correspond to the
// leading rows it scored. Any remaining rows use their retrieval scores.
type Reranker interface {
	Rerank(query string, rows []store.Row) ([]store.Row, []float64, error)
}

type Identity struct{}

func (Identity) Rerank(_ string, rows []store.Row) ([]store.Row, []float64, error) {
	s := make([]float64, len(rows))
	for i := range s {
		s[i] = float64(len(rows) - i) // preserve incoming order
	}
	return rows, s, nil
}

// rerankWindow is the candidate window for rerankers without a configured size.
const rerankWindow = 50

// Run executes a search and returns up to limit session-level results.
// A RerankError accompanies usable results in their original retrieval order.
func Run(st *store.Store, em *embed.Client, query string, mode Mode, f store.Filter, limit int, rr Reranker) ([]Result, error) {
	results, _, err := RunCountingOtherDims(st, em, query, mode, f, limit, rr)
	return results, err
}

// OtherDims counts chunks whose vectors differ in size from the query's.
type OtherDims struct{ Interactive, Exec int }

// RunCountingOtherDims is Run, and also counts the chunks it left out of the
// semantic ranking because their vectors differ in size from the query's.
func RunCountingOtherDims(st *store.Store, em *embed.Client, query string, mode Mode, f store.Filter, limit int, rr Reranker) (results []Result, otherDims OtherDims, err error) {
	if !ValidMode(mode) {
		return nil, OtherDims{}, fmt.Errorf("unknown search mode %q (want hybrid, semantic, or lexical)", mode)
	}
	if rr == nil {
		rr = Identity{}
	}
	if limit <= 0 {
		return []Result{}, OtherDims{}, nil
	}
	_, identity := rr.(Identity)
	want := limit
	if sized, ok := rr.(interface{ candidateLimit() int }); ok {
		want = max(want, sized.candidateLimit())
	} else if !identity {
		want = max(want, rerankWindow)
	}
	keep := sessionFilter(f)

	// Embed the query before opening the SQLite read snapshot so network I/O
	// never holds a WAL reader open.
	var qv []float32
	if mode != ModeLexical {
		var err error
		qv, err = em.EmbedQuery(query)
		if err != nil {
			return nil, OtherDims{}, &QueryEmbeddingError{Err: err}
		}
	}

	var top []store.Row
	var score map[int64]float64
	if err := st.WithReadSnapshot(func() error {
		var semChunks []semHit
		var lexHits []chunkHit
		var err error
		if mode != ModeLexical {
			if semChunks, otherDims, err = semanticChunks(st, em.Model, qv, f, keep); err != nil {
				return err
			}
		}
		if mode != ModeSemantic {
			if lexHits, err = lexicalChunks(st, query, f, want, keep); err != nil {
				return err
			}
		}

		var ranked []session
		switch mode {
		case ModeSemantic:
			ranked = rankSemanticSessions(semChunks)
		case ModeLexical:
			ranked = rankSessions(lexHits)
			for i := range ranked {
				ranked[i].score = 1.0 / float64(i+1)
			}
		default:
			ranked = fuseChunks(semChunks, lexHits)
		}
		top, score, err = hydrateCandidates(st, ranked, want, keep)
		return err
	}); err != nil {
		return nil, OtherDims{}, err
	}

	// Optional reranking pass over the session-level window.
	reranked := top
	var rrScores []float64
	var rerankErr *RerankError
	if !identity && len(top) > 0 {
		rows, scores, err := rr.Rerank(query, top)
		if err == nil {
			reranked, rrScores = rows, scores
		} else if !errors.As(err, &rerankErr) {
			return nil, OtherDims{}, err
		}
	}

	results = make([]Result, 0, min(limit, len(reranked)))
	for i, r := range reranked {
		sc := score[r.ID]
		if i < len(rrScores) {
			sc = rrScores[i]
		}
		results = append(results, Result{
			Source: r.Source, SessionID: r.SessionID, Project: r.Project,
			Title: resultTitle(st, r), Role: r.Role, Ts: r.Ts, Path: r.Path, Score: sc,
			Snippet: querySnippet(r.Text, query, snippetRunes),
		})
		if len(results) >= limit {
			break
		}
	}
	if rerankErr != nil {
		return results, otherDims, rerankErr
	}
	return results, otherDims, nil
}

// Hydrate only the representatives selected after ranking and fusion. Continue
// down the ranking if reindexing removed a representative during the search.
func hydrateCandidates(st *store.Store, ranked []session, want int, keep func(store.Row) bool) ([]store.Row, map[int64]float64, error) {
	want = min(want, len(ranked))
	top := make([]store.Row, 0, want)
	scores := make(map[int64]float64, want)
	for len(ranked) > 0 && len(top) < want {
		n := min(want-len(top), len(ranked))
		var ids []int64
		for _, s := range ranked[:n] {
			if s.best.Path == "" { // semantic representative still needs its row
				ids = append(ids, s.best.ID)
			}
		}
		rows, err := st.RowsByIDs(ids)
		if err != nil {
			return nil, nil, err
		}
		for _, s := range ranked[:n] {
			r := *s.best
			if r.Path == "" {
				var ok bool
				r, ok = rows[r.ID]
				if !ok || r.Ts != s.best.Ts || sessionKey(&r) != s.key || !keep(r) {
					continue
				}
			}
			top = append(top, r)
			scores[r.ID] = s.score
		}
		ranked = ranked[n:]
	}
	return top, scores, nil
}

// RunAll finds sessions where EVERY keyword and quoted phrase appears somewhere in
// the session or its cached summary (not necessarily the same chunk). It
// intersects the per-term session sets and ranks survivors by summed match
// strength. Pure lexical — no embeddings, so it works even if Ollama is down.
func RunAll(st *store.Store, query string, f store.Filter, limit int) ([]Result, error) {
	return runAll(st, query, f, limit, sessionFilter(f))
}

// sessionsMatching finds the sessions with a term in a chunk or in their summary.
func sessionsMatching(st *store.Store, match string, f store.Filter) (store.SessionHits, error) {
	hits, err := st.SessionsMatching(match, f)
	if err != nil {
		return nil, err
	}
	summaries, err := st.SummarySessionsMatching(match, f)
	if err != nil {
		return nil, err
	}
	hits.Merge(summaries)
	return hits, nil
}

func runAll(st *store.Store, query string, f store.Filter, limit int, keepSession func(store.Row) bool) ([]Result, error) {
	terms := requiredTerms(query)
	if len(terms) == 0 || limit <= 0 {
		return []Result{}, nil
	}

	perTerm := make([]store.SessionHits, len(terms))
	for i, t := range terms {
		m, err := sessionsMatching(st, t, f)
		if err != nil {
			return nil, err
		}
		if len(m) == 0 {
			return []Result{}, nil
		}
		perTerm[i] = m
	}

	// Intersect session keys across all terms.
	inter := map[string]bool{}
	for k := range perTerm[0] {
		inter[k] = true
	}
	for _, m := range perTerm[1:] {
		for k := range inter {
			if _, ok := m[k]; !ok {
				delete(inter, k)
			}
		}
	}

	// A path or identifier matches with its parts anywhere in the session, but
	// sessions that have it in one piece rank first.
	var whole []store.SessionHits
	if len(inter) > 0 {
		for _, p := range splitWordPhrases(query) {
			m, err := sessionsMatching(st, p, f)
			if err != nil {
				return nil, err
			}
			whole = append(whole, m)
		}
	}
	bestLive := func(hits map[string]store.SessHit) (best store.SessHit, found bool) {
		for _, h := range hits {
			if (!found || h.BetterThan(best)) && keepSession(h.Row) {
				best, found = h, true
			}
		}
		return best, found
	}

	type agg struct {
		whole int
		total float64
		row   store.Row
	}
	var list []agg
session:
	for k := range inter {
		var total, bestScore float64
		var best store.Row
		first := true
		for _, m := range perTerm {
			h, found := bestLive(m[k])
			if !found {
				continue session // this term only matched filtered copies
			}
			total += h.Score
			if first || h.Score > bestScore {
				best, bestScore, first = h.Row, h.Score, false
			}
		}
		n := 0
		for _, m := range whole {
			if h, found := bestLive(m[k]); found {
				total += h.Score
				if n == 0 {
					best = h.Row
				}
				n++
			}
		}
		list = append(list, agg{n, total, best})
	}
	sort.Slice(list, func(i, j int) bool {
		if list[i].whole != list[j].whole {
			return list[i].whole > list[j].whole
		}
		if list[i].total != list[j].total {
			return list[i].total > list[j].total
		}
		return list[i].row.Ts > list[j].row.Ts
	})

	results := make([]Result, 0, limit)
	for _, a := range list {
		r := a.row
		results = append(results, Result{
			Source: r.Source, SessionID: r.SessionID, Project: r.Project,
			Title: resultTitle(st, r), Role: r.Role, Ts: r.Ts, Path: r.Path, Score: a.total,
			Snippet: querySnippet(r.Text, query, snippetRunes),
		})
		if len(results) >= limit {
			break
		}
	}
	return results, nil
}

func resultTitle(st *store.Store, r store.Row) string {
	if title, ok := st.SessionTitle(r.Path); ok {
		return title
	}
	if strings.TrimSpace(r.Title) != "" {
		return r.Title
	}
	// Older indexes have no cached fallback title. Read only the session
	// being returned so search can show its title before a registry refresh.
	sf, closeSession, err := adapter.OpenSession(r.Path, r.Source)
	if err != nil {
		return r.Title
	}
	defer closeSession()
	info, _ := adapter.ReadInfo(sf)
	return info.Title
}

func cosineBytes(q []float32, qNorm float64, raw []byte) float32 {
	if len(q) == 0 || len(raw) != len(q)*4 || qNorm == 0 {
		return 0
	}
	var dot, nb float64
	i := 0
	for ; i+3 < len(q); i += 4 {
		b := raw[i*4 : i*4+16]
		b0 := float64(math.Float32frombits(binary.LittleEndian.Uint32(b)))
		b1 := float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4:])))
		b2 := float64(math.Float32frombits(binary.LittleEndian.Uint32(b[8:])))
		b3 := float64(math.Float32frombits(binary.LittleEndian.Uint32(b[12:])))
		dot += float64(q[i]) * b0
		dot += float64(q[i+1]) * b1
		dot += float64(q[i+2]) * b2
		dot += float64(q[i+3]) * b3
		nb += b0 * b0
		nb += b1 * b1
		nb += b2 * b2
		nb += b3 * b3
	}
	for ; i < len(q); i++ {
		b := float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:])))
		dot += float64(q[i]) * b
		nb += b * b
	}
	if nb == 0 {
		return 0
	}
	return float32(dot / (qNorm * math.Sqrt(nb)))
}
