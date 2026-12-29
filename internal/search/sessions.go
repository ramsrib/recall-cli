package search

import (
	"math"
	"sort"

	"github.com/ramsrib/recall-cli/internal/store"
)

// chunkHit is the score of one live chunk or summary from a single retriever.
type chunkHit struct {
	row   *store.Row
	score float64
	tier  matchTier
}

// matchTier is how fully a lexical hit matches the query. It outranks the score.
type matchTier int

const (
	relaxedMatch matchTier = iota // any concept
	strictMatch                   // every concept, possibly scattered
	exactMatch                    // a quoted phrase or identifier in one piece
)

func (h chunkHit) betterThan(other chunkHit) bool {
	if h.tier != other.tier {
		return h.tier > other.tier
	}
	if h.score != other.score {
		return h.score > other.score
	}
	if h.row.Ts != other.row.Ts {
		return h.row.Ts > other.row.Ts
	}
	return h.row.ID < other.row.ID
}

// session is one ranked session and the chunk or summary that represents it.
type session struct {
	key   string
	best  *store.Row
	score float64
	tier  matchTier // of the best chunk
}

func sessionKey(r *store.Row) string { return r.Source + "\x00" + r.SessionID }

// rankSessions keeps the best chunk of each session (MaxP). Adding up several
// chunks would favor sessions with thousands of them.
func rankSessions(hits []chunkHit) []session {
	best := map[string]chunkHit{}
	for _, h := range hits {
		key := sessionKey(h.row)
		if prev, ok := best[key]; !ok || h.betterThan(prev) {
			best[key] = h
		}
	}

	out := make([]session, 0, len(best))
	for key, h := range best {
		out = append(out, session{key: key, best: h.row, score: h.score, tier: h.tier})
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i], out[j]
		return chunkHit{row: a.best, score: a.score, tier: a.tier}.
			betterThan(chunkHit{row: b.best, score: b.score, tier: b.tier})
	})
	return out
}

// semHit is one live chunk's semantic cosine score before hydration.
type semHit struct {
	id, ts            int64
	source, sessionID string
	score             float64
}

// semanticChunks scores the live chunks against the query vector. Vectors of
// another size say nothing about the query, so it counts them instead.
func semanticChunks(st *store.Store, model string, qv []float32, f store.Filter, keep func(store.Row) bool) (hits []semHit, otherDims OtherDims, err error) {
	// Only rank chunks embedded with the query model — vectors from other
	// models occupy a different space, so cosine against them is noise.
	// Lexical search is model-agnostic and still sees every chunk.
	var qSquared float64
	for _, x := range qv {
		qSquared += float64(x) * float64(x)
	}
	qNorm := math.Sqrt(qSquared)

	err = st.ScanEmbeddings(f, model, func(id int64, source, sessionID, path, mode string, ts int64, raw []byte) error {
		if !keep(store.Row{ID: id, Source: source, SessionID: sessionID, Path: path, Mode: mode, Ts: ts}) {
			return nil
		}
		if len(raw) != len(qv)*4 {
			if mode == "exec" {
				otherDims.Exec++
			} else {
				otherDims.Interactive++
			}
			return nil
		}
		hits = append(hits, semHit{
			id: id, ts: ts, source: source, sessionID: sessionID,
			score: float64(cosineBytes(qv, qNorm, raw)),
		})
		return nil
	})
	if err != nil {
		return nil, OtherDims{}, err
	}
	sort.Slice(hits, func(i, j int) bool {
		a, b := hits[i], hits[j]
		if a.score != b.score {
			return a.score > b.score
		}
		if a.ts != b.ts {
			return a.ts > b.ts
		}
		return a.id < b.id
	})
	return hits, otherDims, nil
}

func rankSemanticSessions(hits []semHit) []session {
	seen := make(map[string]bool)
	out := make([]session, 0, min(len(hits), 256))
	for i := range hits {
		h := hits[i]
		key := h.source + "\x00" + h.sessionID
		if seen[key] {
			continue
		}
		seen[key] = true
		rep := &store.Row{ID: h.id, Source: h.source, SessionID: h.sessionID, Ts: h.ts}
		out = append(out, session{key: key, best: rep, score: h.score})
	}
	return out
}

// lexicalChunks ranks live chunks and cached summaries by full-text match,
// fullest matches first. Each tier has its own chunk and summary windows.
func lexicalChunks(st *store.Store, query string, f store.Filter, want int, keep func(store.Row) bool) ([]chunkHit, error) {
	exact, strict, relaxed := buildLexicalQueries(query)
	exactNeedles := exactPhrases(query)
	lowest := relaxedMatch
	if strict == "" {
		lowest = strictMatch // a single concept, so any hit has all of them
	}
	var hits []chunkHit
	seen := map[int64]bool{}
	sources := []struct {
		fetch func(string, store.Filter, int) ([]store.Row, error)
		live  map[string]bool
	}{{st.LexicalSummaries, map[string]bool{}}, {st.Lexical, map[string]bool{}}}
	for _, t := range []struct {
		match string
		tier  matchTier
	}{{exact, exactMatch}, {strict, strictMatch}, {relaxed, lowest}} {
		if t.match == "" {
			continue
		}
		for _, src := range sources {
			for window := 300; ; window *= 2 {
				rows, err := src.fetch(t.match, f, window)
				if err != nil {
					return nil, err
				}
				for i := range rows {
					r := &rows[i]
					// Skip rows judged in a higher tier or smaller window. Only
					// live ones count as seen, because an older copy of a
					// deleted transcript has the same summary ID.
					if seen[r.ID] || !keep(*r) {
						continue
					}
					if t.tier == exactMatch && !hasLiteralExact(r, exactNeedles) {
						// Porter stemming matched a different inflected form
						// (e.g. local/bin/retry for local/bin/retries). Leave it
						// to the lower tiers, which check the rest of the query.
						continue
					}
					seen[r.ID] = true
					hits = append(hits, chunkHit{row: r, score: r.LexScore, tier: t.tier})
					src.live[sessionKey(r)] = true
				}
				if len(src.live) >= want || len(rows) < window {
					break
				}
			}
		}
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].betterThan(hits[j]) })
	return hits, nil
}

// Reciprocal-rank fusion at the chunk level, then collapsed to best chunk per
// session (MaxP). Requiring the same chunk to score well in both semantic and
// lexical prevents unrelated turns in mega-sessions from falsely reinforcing
// each other, while tier weights keep exact path/phrase hits at the top.
const (
	rrfK               = 60.0
	crossChunkSemBoost = 0.15
	summarySemBoost    = 0.35 // summaries have no vectors of their own
)

var lexicalWeight = map[matchTier]float64{exactMatch: 2.2, strictMatch: 1.15, relaxedMatch: 1.0}

// fuseChunks merges both rankings. The two scans are separate reads, so a
// concurrent reindex can delete a chunk after the semantic scan and give its ID
// to another chunk before the lexical query. Hits therefore merge only when the
// session and timestamp agree as well as the ID.
func fuseChunks(sem []semHit, lex []chunkHit) []session {
	type fused struct {
		key   string
		row   *store.Row
		score float64
		tier  matchTier
		id    int64
	}
	semByID := make(map[int64]*fused, len(sem))
	order := make([]*fused, 0, len(sem)+len(lex))
	semSessBest := make(map[string]int, 256) // first (best) semantic chunk rank per session

	for rank, h := range sem {
		if h.score < 0 {
			continue // opposite-direction vectors must not earn a positive hybrid boost
		}
		key := h.source + "\x00" + h.sessionID
		if _, ok := semSessBest[key]; !ok {
			semSessBest[key] = rank
		}
		f := &fused{
			key:   key,
			row:   &store.Row{ID: h.id, Source: h.source, SessionID: h.sessionID, Ts: h.ts},
			score: 1.0 / (rrfK + float64(rank+1)),
			id:    h.id,
		}
		semByID[h.id] = f
		order = append(order, f)
	}
	for rank, h := range lex {
		lexScore := lexicalWeight[h.tier] / (rrfK + float64(rank+1))
		key := sessionKey(h.row)
		if f, ok := semByID[h.row.ID]; ok && f.key == key && f.row.Ts == h.row.Ts {
			f.score += lexScore
			f.row = h.row // already hydrated; keep lexical chunk row
			f.tier = h.tier
			continue
		}
		score := lexScore
		// When lexical matches a chunk (or cached summary) without a matching
		// semantic vector on that exact chunk, add a small damped boost if the
		// same session also matched semantically. This rewards cross-chunk
		// agreement without letting mega-sessions beat focused same-chunk hits.
		if sr, ok := semSessBest[key]; ok {
			boost := crossChunkSemBoost
			if h.row.ID < 0 {
				boost = summarySemBoost
			}
			score += boost / (rrfK + float64(sr+1))
		}
		order = append(order, &fused{key: key, row: h.row, score: score, tier: h.tier, id: h.row.ID})
	}

	sort.Slice(order, func(i, j int) bool {
		if order[i].score != order[j].score {
			return order[i].score > order[j].score
		}
		return order[i].id < order[j].id
	})
	seen := make(map[string]bool)
	out := make([]session, 0, min(len(order), 256))
	for _, f := range order {
		if seen[f.key] {
			continue
		}
		seen[f.key] = true
		out = append(out, session{key: f.key, best: f.row, score: f.score, tier: f.tier})
	}
	return out
}
