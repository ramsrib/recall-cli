// Package embed wraps a local Ollama server for text embeddings.
//
// The model is configurable (default embeddinggemma). Embedding dimension is whatever
// the model returns — nothing here assumes a fixed size, so swapping models
// only requires a reindex. A model spec can request a dimension with @<dim>.
//
// Network note: this talks to OLLAMA_HOST, which defaults to localhost but is a
// plain env var. If it is set to a remote server, every document chunk and every
// search query is sent there.
package embed

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// DefaultModel is the embedder used for new indexes. embeddinggemma (300M, 768d)
// beat qwen3-embedding:0.6b and qwen3-embedding:4b@1024/@512 on our 58-query
// hybrid eval at smaller DB size and ~3x faster indexing — see docs/embedding-models.md.
// Existing indexes inherit their recorded meta.embed_model automatically.
const DefaultModel = "embeddinggemma"

const (
	defaultPort         = "11434"
	defaultQueryTimeout = 10 * time.Second
)

// Asymmetric-retrieval conditioning differs by model family.
//
// bge/nomic: a static prefix on each side ("search_document: " / "search_query: ").
// Qwen3-Embedding: documents are embedded bare, and the *query* carries a
// natural-language task instruction ("Instruct: <task>\nQuery: <text>").
// EmbeddingGemma: documents use "title: none | text: <text>" and queries use
// "task: search result | query: <text>".
// Snowflake Arctic Embed: documents are bare and queries use "query: <text>".
const (
	docPrefix   = "search_document: "
	queryPrefix = "search_query: "
	// qwenTask is the retrieval instruction prepended to Qwen3 queries.
	qwenTask = "Given a search query, retrieve relevant Claude Code, Codex, or Antigravity session transcripts."
)

// docInput conditions a document for embedding per the model's recipe.
func (c *Client) docInput(text string) string {
	low := strings.ToLower(c.Model)
	switch {
	case strings.Contains(low, "qwen3"), strings.Contains(low, "arctic-embed"):
		return text
	case strings.Contains(low, "embeddinggemma"):
		if strings.HasPrefix(text, "title: ") {
			return text
		}
		return "title: none | text: " + text
	default:
		return docPrefix + text
	}
}

// queryInput conditions a search query for embedding per the model's recipe.
func (c *Client) queryInput(q string) string {
	low := strings.ToLower(c.Model)
	switch {
	case strings.Contains(low, "qwen3"):
		return "Instruct: " + qwenTask + "\nQuery: " + q
	case strings.Contains(low, "embeddinggemma"):
		return "task: search result | query: " + q
	case strings.Contains(low, "arctic-embed"):
		return "query: " + q
	default:
		return queryPrefix + q
	}
}

type Client struct {
	http         *http.Client
	host         string
	endpoint     string
	modelErr     error
	hostErr      error
	ollamaModel  string
	dims         int
	Model        string
	QueryTimeout time.Duration // timeout for single-query search embeddings
}

// New returns a client. Model resolution order: explicit arg, RECALL_EMBED_MODEL, DefaultModel.
// Host resolution: OLLAMA_HOST or http://localhost:11434.
func New(model string) *Client {
	if model == "" {
		model = os.Getenv("RECALL_EMBED_MODEL")
	}
	if model == "" {
		model = DefaultModel
	}
	host := strings.TrimSpace(os.Getenv("OLLAMA_HOST"))
	if host == "" {
		host = "http://localhost:" + defaultPort
	}
	c := &Client{
		http:         &http.Client{Timeout: 5 * time.Minute},
		host:         host,
		Model:        model,
		QueryTimeout: defaultQueryTimeout,
	}
	c.ollamaModel, c.dims, c.modelErr = parseModelSpec(model)
	u, err := parseHost(host)
	if err != nil {
		// The raw value can hold credentials, and both of these are printed
		// and saved in the run history.
		if hasSecretPart(host) {
			c.host = "[redacted]"
		}
		c.hostErr = fmt.Errorf("invalid OLLAMA_HOST %q: %w", c.host, err)
	} else {
		c.host = strings.TrimRight(u.Redacted(), "/")
		c.endpoint = u.JoinPath("api", "embed").String()
	}
	return c
}

func parseModelSpec(model string) (ollamaModel string, dims int, err error) {
	at := strings.LastIndexByte(model, '@')
	if at < 0 {
		return model, 0, nil
	}
	suffix := model[at+1:]
	dims, err = strconv.Atoi(suffix)
	if at == 0 || err != nil || dims <= 0 || strconv.Itoa(dims) != suffix {
		return "", 0, fmt.Errorf("invalid embedding model %q: expected model@<positive dimension> using decimal digits without leading zeros", model)
	}
	return model[:at], dims, nil
}

// hasSecretPart reports whether a URL that may not parse could hold user info,
// a query, or a fragment.
func hasSecretPart(host string) bool { return strings.ContainsAny(host, "@?#") }

func parseHost(host string) (*url.URL, error) {
	bare := !strings.Contains(host, "://")
	if bare {
		if strings.Contains(host, ":") && net.ParseIP(host) != nil {
			host = "[" + host + "]"
		}
		host = "http://" + host
	}
	u, err := url.Parse(host)
	if err != nil {
		if hasSecretPart(host) {
			return nil, errors.New("malformed URL") // the parse error quotes parts of it
		}
		return nil, err
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" {
		return nil, errors.New("expected an HTTP or HTTPS host")
	}
	if u.ForceQuery || u.RawQuery != "" || u.Fragment != "" {
		return nil, errors.New("query strings and fragments are unsupported")
	}
	if port := u.Port(); port != "" {
		if n, err := strconv.ParseUint(port, 10, 16); err != nil || n == 0 {
			return nil, fmt.Errorf("invalid port %q", port)
		}
	} else if bare {
		u.Host = net.JoinHostPort(u.Hostname(), defaultPort)
	}
	return u, nil
}

type embedReq struct {
	Model      string   `json:"model"`
	Input      []string `json:"input"`
	Dimensions int      `json:"dimensions,omitempty"`
}

type embedResp struct {
	Embeddings [][]float32 `json:"embeddings"`
}

// Host is the Ollama server this client embeds with.
func (c *Client) Host() string { return c.host }

// Validate reports invalid configuration without contacting Ollama.
func (c *Client) Validate() error { return errors.Join(c.modelErr, c.hostErr) }

// ValidateModel reports an invalid model spec independently of the Ollama host.
func (c *Client) ValidateModel() error { return c.modelErr }

// UnreachableError reports a transport failure contacting Ollama.
type UnreachableError struct {
	Host string
	Err  error
}

func (e *UnreachableError) Error() string {
	return fmt.Sprintf("ollama unreachable at %s (is it running?): %v", e.Host, e.Err)
}

func (e *UnreachableError) Unwrap() error { return e.Err }

func isConnectivityError(err error) bool {
	var netErr net.Error
	var dnsErr *net.DNSError
	var opErr *net.OpError
	return (errors.As(err, &netErr) && netErr.Timeout()) ||
		errors.As(err, &dnsErr) || (errors.As(err, &opErr) && opErr.Op == "dial") ||
		errors.Is(err, syscall.ECONNREFUSED) || errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.EPIPE) || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF)
}

func (c *Client) post(ctx context.Context, texts []string) ([][]float32, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	body, _ := json.Marshal(embedReq{Model: c.ollamaModel, Input: texts, Dimensions: c.dims})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.http.Do(req)
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if err != nil {
		if isConnectivityError(err) {
			return nil, &UnreachableError{Host: c.host, Err: err}
		}
		return nil, fmt.Errorf("ollama request failed: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("ollama /api/embed %s: %s", resp.Status, b)
	}
	var er embedResp
	if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
		return nil, err
	}
	return er.Embeddings, nil
}

// EmbedDocuments embeds chunk texts using the model's document recipe. Cancelling ctx
// abandons the request in flight.
func (c *Client) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	in := make([]string, len(texts))
	for i, t := range texts {
		in[i] = c.docInput(t)
	}
	vs, err := c.post(ctx, in)
	if err != nil {
		return nil, err
	}
	if len(vs) != len(texts) {
		return nil, fmt.Errorf("embed count mismatch: got %d want %d", len(vs), len(texts))
	}
	for _, v := range vs {
		if err := c.checkDimension(len(v)); err != nil {
			return nil, err
		}
		if len(v) == 0 {
			return nil, errors.New("empty document embedding returned")
		}
		normalizeL2(v)
	}
	return vs, nil
}

// EmbedQuery embeds a search query using the model's query recipe under QueryTimeout
// so a stalled Ollama falls back to lexical search quickly rather than waiting
// for the 5-minute batch indexing timeout.
func (c *Client) EmbedQuery(q string) ([]float32, error) {
	timeout := c.QueryTimeout
	if timeout <= 0 {
		timeout = defaultQueryTimeout
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	vs, err := c.post(ctx, []string{c.queryInput(q)})
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return nil, &UnreachableError{Host: c.host, Err: err}
		}
		return nil, err
	}
	if len(vs) != 1 {
		return nil, fmt.Errorf("no embedding returned for query")
	}
	if err := c.checkDimension(len(vs[0])); err != nil {
		return nil, err
	}
	if len(vs[0]) == 0 {
		return nil, fmt.Errorf("no embedding returned for query")
	}
	normalizeL2(vs[0])
	return vs[0], nil
}

func (c *Client) checkDimension(size int) error {
	if c.dims > 0 && size != c.dims {
		return fmt.Errorf("embed dimension mismatch for %s: got %d want %d", c.Model, size, c.dims)
	}
	return nil
}

func normalizeL2(v []float32) {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if sum == 0 {
		return
	}
	norm := math.Sqrt(sum)
	for i, x := range v {
		v[i] = float32(float64(x) / norm)
	}
}
