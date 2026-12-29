package safehttp

import (
	"net/url"
	"strings"
	"testing"
	"time"
)

func TestCleanHidesEveryFormOfACredential(t *testing.T) {
	for _, tc := range []struct{ rawURL, text, want string }{
		{"http://host/?key=a%2Fb%2Bc+d", "a%2Fb%2Bc+d a/b+c d a%2Fb+c%20d", "[redacted] [redacted] [redacted]"},
		{"http://host/?key=secret&other=secretlonger", "secretlonger secret", "[redacted] [redacted]"},
		{"http://host/?baretoken", "got baretoken", "got [redacted]"},
		{"http://me:pw@host/", "me sent pw and bWU6cHc=", "me sent [redacted] and [redacted]"},
		{"http://tok@host/", "tok or dG9rOg==", "[redacted] or [redacted]"},
		{"http://host/?v=1", "dial 127.0.0.1: refused", "dial 127.0.0.1: refused"},
		{"http://host/", "nothing to hide", "nothing to hide"},
	} {
		u, err := url.Parse(tc.rawURL)
		if err != nil {
			t.Fatal(err)
		}
		if got := NewClient(u, time.Second).Clean(tc.text); got != tc.want {
			t.Errorf("%s: Clean(%q) = %q, want %q", strings.SplitN(tc.rawURL, "?", 2)[0], tc.text, got, tc.want)
		}
	}
}
