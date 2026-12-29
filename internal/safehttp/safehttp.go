// Package safehttp holds the rules for the servers recall sends private text to:
// requests stay on the configured server, and its credentials stay out of
// output and the run history.
package safehttp

import (
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"time"
)

// NewClient returns a client that follows redirects only within the scheme,
// host and port it was sent to. A 307 or 308 repeats the request body, which
// holds transcript text, and the Referer header holds the first URL's query.
func NewClient(timeout time.Duration) *http.Client {
	return &http.Client{Timeout: timeout, CheckRedirect: func(req *http.Request, via []*http.Request) error {
		if origin(req.URL) != origin(via[0].URL) {
			return fmt.Errorf("refused a redirect to another server, %s (to use it, configure that address)", origin(req.URL))
		}
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		return nil
	}}
}

func origin(u *url.URL) string {
	scheme, port := strings.ToLower(u.Scheme), u.Port()
	if port == "" {
		port = map[string]string{"http": "80", "https": "443"}[scheme]
	}
	return scheme + "://" + strings.ToLower(u.Hostname()) + ":" + port
}

// RequestError drops the wrapper that http.Client puts around a failed request.
// It prints the URL, whose user info and query can hold credentials.
func RequestError(err error) error {
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		return urlErr.Err
	}
	return err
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
