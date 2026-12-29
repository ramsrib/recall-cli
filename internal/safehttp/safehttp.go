// Package safehttp holds the rules for the servers recall sends private text to:
// requests stay on the configured server, and its credentials stay out of
// output and the run history.
package safehttp

import (
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Client sends requests to one configured URL.
//
// It follows redirects only within that URL's scheme, host and port: a 307 or
// 308 repeats the request body, which holds transcript text, and the Referer
// header holds the first URL's query.
//
// A server can copy credentials into anything it answers, in any encoding. So
// its words are shown only if there were none in the request: the configured URL
// has none, and no redirect, which can add some anywhere in the address, came
// before the answer. Otherwise Describe and Error use only recall's own words.
// All text and errors that come from a response must go through them. Errors
// from Do already have.
type Client struct {
	http    http.Client
	private bool // the URL has credentials
}

// NewClient returns a client for the server at u.
func NewClient(u *url.URL, timeout time.Duration) *Client {
	return &Client{
		http:    http.Client{Timeout: timeout, Transport: sameServer{http.DefaultTransport}},
		private: u.User != nil || u.RawQuery != "",
	}
}

// Do sends req. Its errors don't include the URL, and keep their type.
func (c *Client) Do(req *http.Request) (*http.Response, error) {
	resp, err := c.http.Do(req)
	if err != nil {
		var urlErr *url.Error
		if errors.As(err, &urlErr) {
			err = urlErr.Err // the wrapper prints the URL
		}
		return nil, c.Error(nil, err) // sameServer covers the redirects
	}
	return resp, nil
}

func (c *Client) hides(resp *http.Response) bool {
	return c.private || (resp != nil && redirected(resp.Request))
}

// redirected reports whether a redirect led to req.
func redirected(req *http.Request) bool { return req != nil && req.Response != nil }

// Describe returns the status of a failed request and, if there is one, the
// server's explanation.
func (c *Client) Describe(resp *http.Response, body []byte) string {
	if c.hides(resp) {
		status := strings.TrimSpace(strconv.Itoa(resp.StatusCode) + " " + http.StatusText(resp.StatusCode))
		return status + " (the server's message is hidden because it could repeat credentials from the address)"
	}
	if len(body) == 0 {
		return resp.Status
	}
	return resp.Status + ": " + string(body)
}

// Error makes an error from reading a response safe to show. The result keeps
// the type of err.
func (c *Client) Error(resp *http.Response, err error) error {
	if err == nil || !c.hides(resp) {
		return err
	}
	return &privateError{err}
}

type privateError struct{ err error }

func (e *privateError) Unwrap() error { return e.err }

// Error names the failure without quoting err, except for the parts of it that
// come from this machine.
func (e *privateError) Error() string {
	var (
		netErr  net.Error
		dnsErr  *net.DNSError
		opErr   *net.OpError
		certErr *tls.CertificateVerificationError
		refused *refusedRedirect
	)
	switch {
	case errors.Is(e.err, context.Canceled):
		return context.Canceled.Error()
	case errors.As(e.err, &refused):
		return refused.private()
	case errors.As(e.err, &netErr) && netErr.Timeout():
		return "timed out"
	case errors.As(e.err, &dnsErr):
		return dnsErr.Error()
	case errors.As(e.err, &opErr) && (opErr.Op == "dial" || opErr.Op == "read" || opErr.Op == "write"):
		return opErr.Error()
	case errors.Is(e.err, io.EOF), errors.Is(e.err, io.ErrUnexpectedEOF):
		return "the server closed the connection"
	case errors.As(e.err, &certErr):
		return "the server's certificate could not be verified"
	case errors.Is(e.err, http.ErrSchemeMismatch):
		return http.ErrSchemeMismatch.Error()
	}
	return "the server sent an invalid response"
}

// sameServer refuses a redirect before http.Client sees it, whose own error for
// a malformed address quotes the header.
type sameServer struct{ next http.RoundTripper }

func (t sameServer) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := t.roundTrip(req)
	if err != nil && redirected(req) {
		err = &privateError{err}
	}
	return resp, err
}

func (t sameServer) roundTrip(req *http.Request) (*http.Response, error) {
	resp, err := t.next.RoundTrip(req)
	if err != nil || resp.StatusCode < 300 || resp.StatusCode > 399 || resp.Header.Get("Location") == "" {
		return resp, err
	}
	target, err := resp.Location()
	if err == nil && origin(target) == origin(req.URL) {
		return resp, nil
	}
	resp.Body.Close()
	if err != nil {
		target = nil
	}
	return nil, &refusedRedirect{req.URL, target}
}

type refusedRedirect struct{ from, to *url.URL } // to is nil if the address was invalid

func (e *refusedRedirect) Error() string {
	if e.to == nil {
		return "refused a redirect to an invalid address"
	}
	return fmt.Sprintf("refused a redirect to another server, %s (to use it, configure that address)", origin(e.to))
}

func (e *refusedRedirect) private() string {
	switch {
	case e.to == nil:
		return e.Error()
	case e.from.Scheme == "http" && e.to.Scheme == "https" && strings.EqualFold(e.from.Hostname(), e.to.Hostname()):
		return "refused a redirect to https on the same host (to use it, configure an https address)"
	}
	return "refused a redirect to another server"
}

func origin(u *url.URL) string {
	scheme, port := strings.ToLower(u.Scheme), u.Port()
	if port == "" {
		port = map[string]string{"http": "80", "https": "443"}[scheme]
	}
	return scheme + "://" + strings.ToLower(u.Hostname()) + ":" + port
}

// DisplayURL is a configured URL without the parts that can hold credentials:
// the user info (a key can be the user name), query and fragment. A URL that
// can't be parsed, or was split in the middle of a password, is hidden whole if
// it might have one of them.
func DisplayURL(raw string) string {
	u, err := url.Parse(raw)
	users := 0
	if err == nil && u.User != nil {
		users = 1
	}
	if err != nil || u.Host == "" || strings.Count(raw, "@") != users {
		if HasSecretPart(raw) {
			return "[redacted]"
		}
		return raw
	}
	u.User, u.RawQuery, u.ForceQuery, u.Fragment, u.RawFragment = nil, "", false, "", ""
	return u.String()
}

// HasSecretPart reports whether a URL that may not parse could hold user info,
// a query, or a fragment.
func HasSecretPart(raw string) bool { return strings.ContainsAny(raw, "@?#") }

var urlInText = regexp.MustCompile(`([A-Za-z][A-Za-z0-9+.-]*://)(?:[^\s"/?#]*@)?([^\s"?#]*)(?:[?#][^\s"]*)?`)

// serverText matches the messages of older versions that quote a server, up to
// what it wrote.
var serverText = regexp.MustCompile(`(?s)(ollama /api/embed \d{3}|ollama request failed: |json: cannot unmarshal ).*`)

// RedactRun removes the credentials from a run saved by an older version. It
// recorded OLLAMA_HOST in full, and messages that quoted the address, whole or
// in fragments, or a server that could repeat it. The host may be clean already,
// which says nothing about the messages.
func RedactRun(host string, messages ...*string) string {
	const invalidHost = "invalid OLLAMA_HOST "
	for _, msg := range messages {
		if at := strings.Index(*msg, invalidHost); at >= 0 && HasSecretPart((*msg)[at:]) {
			*msg = (*msg)[:at] + invalidHost + `"[redacted]"`
			continue
		}
		*msg = urlInText.ReplaceAllString(*msg, "$1$2")
		*msg = serverText.ReplaceAllString(*msg, "$1 [redacted]")
	}
	return DisplayURL(host)
}
