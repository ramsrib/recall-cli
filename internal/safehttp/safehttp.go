// Package safehttp holds the rules for the servers recall sends private text to:
// requests stay on the configured server, and its credentials stay out of
// output and the run history.
package safehttp

import (
	"encoding/base64"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"strings"
	"time"
)

// Client sends requests to one configured URL.
//
// It follows redirects only within that URL's scheme, host and port: a 307 or
// 308 repeats the request body, which holds transcript text, and the Referer
// header holds the first URL's query.
//
// The server can copy the URL's credentials into anything it answers, so every
// text that comes from a request must pass through Clean before it is shown.
// Errors from Do already have.
type Client struct {
	http    http.Client
	secrets *strings.Replacer
}

// NewClient returns a client for the server at u.
func NewClient(u *url.URL, timeout time.Duration) *Client {
	return &Client{
		http:    http.Client{Timeout: timeout, Transport: sameServer{http.DefaultTransport}},
		secrets: secretReplacer(u),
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
		return nil, &cleanError{c.Clean(err.Error()), err}
	}
	return resp, nil
}

// Clean removes the configured credentials from text the server had a part in.
func (c *Client) Clean(text string) string { return c.secrets.Replace(text) }

type cleanError struct {
	msg string
	err error
}

func (e *cleanError) Error() string { return e.msg }
func (e *cleanError) Unwrap() error { return e.err }

// secretReplacer hides each part of u that can be a credential, in the forms it
// is sent or quoted in.
func secretReplacer(u *url.URL) *strings.Replacer {
	forms := map[string]bool{}
	add := func(secret string, minLen int) {
		for _, form := range []string{secret, url.QueryEscape(secret), url.PathEscape(secret)} {
			if len(form) >= minLen {
				forms[form] = true
			}
		}
	}
	// Names and query values can be ordinary words or numbers, and hiding very
	// short ones would garble every message. A password is always a secret.
	const ordinary = 4
	if u.User != nil {
		name := u.User.Username()
		if password, ok := u.User.Password(); ok && password != "" {
			add(password, 1)
			add(u.User.String(), 1)
			add(base64.StdEncoding.EncodeToString([]byte(name+":"+password)), 1)
			add(name, ordinary)
		} else {
			add(name, 1) // a token
			add(base64.StdEncoding.EncodeToString([]byte(name+":")), 1)
		}
	}
	for _, pair := range strings.FieldsFunc(u.RawQuery, func(r rune) bool { return r == '&' || r == ';' }) {
		key, raw, ok := strings.Cut(pair, "=")
		if !ok {
			raw = key // a bare key
		}
		add(raw, ordinary)
		if value, err := url.QueryUnescape(raw); err == nil {
			add(value, ordinary)
		}
	}
	delete(forms, "")
	// The longest match must win, or the rest of a longer secret would stay.
	ordered := slices.SortedFunc(maps.Keys(forms), func(a, b string) int { return len(b) - len(a) })
	var pairs []string
	for _, form := range ordered {
		pairs = append(pairs, form, "[redacted]")
	}
	return strings.NewReplacer(pairs...)
}

// sameServer refuses a redirect before http.Client sees it, whose own error for
// a malformed address quotes the header.
type sameServer struct{ next http.RoundTripper }

func (t sameServer) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := t.next.RoundTrip(req)
	if err != nil || resp.StatusCode < 300 || resp.StatusCode > 399 || resp.Header.Get("Location") == "" {
		return resp, err
	}
	target, err := resp.Location()
	switch {
	case err != nil:
		err = errors.New("refused a redirect to an invalid address")
	case origin(target) != origin(req.URL):
		err = fmt.Errorf("refused a redirect to another server, %s (to use it, configure that address)", origin(target))
	default:
		return resp, nil
	}
	resp.Body.Close()
	return nil, err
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

// RedactError removes the credentials from an error message saved by an older
// version, which quoted OLLAMA_HOST in full or in fragments.
func RedactError(msg string) string {
	const invalidHost = "invalid OLLAMA_HOST "
	if at := strings.Index(msg, invalidHost); at >= 0 && HasSecretPart(msg[at:]) {
		return msg[:at] + invalidHost + `"[redacted]"`
	}
	return urlInText.ReplaceAllString(msg, "$1$2")
}
