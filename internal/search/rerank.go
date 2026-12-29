package search

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"time"

	"github.com/ramsrib/recall-cli/internal/safehttp"
	"github.com/ramsrib/recall-cli/internal/store"
)

const DefaultRerankTop = 25

// HTTPReranker sends session representatives to a /v1/rerank server.
type HTTPReranker struct {
	Host    string
	Model   string
	TopN    int
	Timeout time.Duration
}

// RerankError reports a failed reranking request after retrieval succeeded.
type RerankError struct{ Err error }

func (e *RerankError) Error() string { return e.Err.Error() }

func (e *RerankError) Unwrap() error { return e.Err }

func (r HTTPReranker) candidateLimit() int {
	if r.TopN <= 0 {
		return DefaultRerankTop
	}
	return r.TopN
}

type rerankRequest struct {
	Model     string   `json:"model,omitempty"`
	Query     string   `json:"query"`
	Documents []string `json:"documents"`
	TopN      int      `json:"top_n"`
}

type rerankHit struct {
	Index          *int     `json:"index"`
	RelevanceScore *float64 `json:"relevance_score"`
	Score          *float64 `json:"score"`
}

func (r HTTPReranker) Rerank(query string, rows []store.Row) ([]store.Row, []float64, error) {
	n := min(len(rows), r.candidateLimit())
	if n == 0 {
		return rows, nil, nil
	}
	body := rerankRequest{Model: r.Model, Query: query, Documents: make([]string, n), TopN: n}
	for i, row := range rows[:n] {
		doc := truncateRunes(row.Text, 1600)
		if row.Title != "" {
			doc = row.Title + "\n" + doc
		}
		body.Documents[i] = doc
	}
	hits, err := r.post(body)
	if err != nil {
		return nil, nil, &RerankError{Err: err}
	}

	type scoredIndex struct {
		index int
		score float64
	}
	order := make([]scoredIndex, 0, n)
	seen := make([]bool, n)
	for _, hit := range hits {
		if hit.Index == nil || *hit.Index < 0 || *hit.Index >= n || seen[*hit.Index] {
			continue
		}
		score := hit.RelevanceScore
		if score == nil {
			score = hit.Score
		}
		if score != nil {
			order = append(order, scoredIndex{*hit.Index, *score})
			seen[*hit.Index] = true
		}
	}
	if len(order) == 0 {
		return nil, nil, &RerankError{Err: fmt.Errorf("/v1/rerank returned no usable scored results")}
	}
	sort.SliceStable(order, func(i, j int) bool { return order[i].score > order[j].score })
	out := make([]store.Row, 0, len(rows))
	scores := make([]float64, 0, len(order))
	for _, hit := range order {
		out = append(out, rows[hit.index])
		scores = append(scores, hit.score)
	}
	for i, row := range rows {
		if i >= n || !seen[i] {
			out = append(out, row)
		}
	}
	return out, scores, nil
}

// rerankBlendK damps rank differences in RRFBlendReranker. It is separate from
// rrfK so tuning retrieval fusion doesn't change the blend.
const rerankBlendK = 60.0

// RRFBlendReranker fuses the retrieval order with another reranker's order by
// reciprocal rank. Swapping two rows ties, so they keep their retrieval order. A
// promoted row passes one above it only if the inner reranker also moved that one
// further down, so a narrow preference can't displace a strong retrieval hit.
type RRFBlendReranker struct{ Inner Reranker }

func (r RRFBlendReranker) candidateLimit() int {
	if sized, ok := r.Inner.(interface{ candidateLimit() int }); ok {
		return sized.candidateLimit()
	}
	return rerankWindow
}

// Rerank returns a blended score for every row. Rows the inner reranker left
// unscored are ranked by their retrieval position alone.
func (r RRFBlendReranker) Rerank(query string, rows []store.Row) ([]store.Row, []float64, error) {
	reranked, innerScores, err := r.Inner.Rerank(query, rows)
	if err != nil {
		return nil, nil, err
	}
	retrievalRank := make(map[int64]int, len(rows))
	for i, row := range rows {
		retrievalRank[row.ID] = i + 1
	}
	type blended struct {
		row       store.Row
		retrieval int
		score     float64
	}
	order := make([]blended, len(reranked))
	for i, row := range reranked {
		rank := retrievalRank[row.ID]
		score := 1 / (rerankBlendK + float64(rank))
		if i < len(innerScores) {
			score += 1 / (rerankBlendK + float64(i+1))
		}
		order[i] = blended{row, rank, score}
	}
	sort.SliceStable(order, func(i, j int) bool {
		if order[i].score != order[j].score {
			return order[i].score > order[j].score
		}
		return order[i].retrieval < order[j].retrieval
	})
	out := make([]store.Row, len(order))
	scores := make([]float64, len(order))
	for i, b := range order {
		out[i], scores[i] = b.row, b.score
	}
	return out, scores, nil
}

func (r HTTPReranker) post(body rerankRequest) ([]rerankHit, error) {
	endpoint, err := rerankEndpoint(r.Host)
	if err != nil {
		return nil, err
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	timeout := r.Timeout
	if timeout <= 0 {
		timeout = 15 * time.Second
	}
	client := safehttp.NewClient(endpoint, timeout)
	req, err := http.NewRequest(http.MethodPost, endpoint.String(), bytes.NewReader(payload))
	if err != nil {
		return nil, errors.New("malformed reranker URL") // the parse error quotes the URL
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("/v1/rerank request failed: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, errors.New("/v1/rerank returned " + client.Describe(resp, nil))
	}
	var decoded struct {
		Results []rerankHit `json:"results"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		return nil, fmt.Errorf("decode /v1/rerank response: %w", client.Error(resp, err))
	}
	if decoded.Results == nil {
		return nil, fmt.Errorf("/v1/rerank response is missing results")
	}
	return decoded.Results, nil
}

func rerankEndpoint(host string) (*url.URL, error) {
	host = strings.TrimSpace(host)
	if !strings.Contains(host, "://") {
		host = "http://" + host
	}
	u, err := url.Parse(host)
	if err != nil {
		return nil, errors.New("malformed reranker URL") // the parse error quotes the URL
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" {
		return nil, fmt.Errorf("expected an HTTP or HTTPS reranker host")
	}
	u.Path = strings.TrimRight(u.Path, "/")
	switch {
	case strings.HasSuffix(u.Path, "/v1/rerank"):
	case strings.HasSuffix(u.Path, "/v1"):
		u.Path += "/rerank"
	default:
		u.Path += "/v1/rerank"
	}
	return u, nil
}

func truncateRunes(s string, n int) string {
	count := 0
	for i := range s {
		if count == n {
			return s[:i]
		}
		count++
	}
	return s
}
