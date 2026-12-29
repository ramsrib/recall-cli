package safehttp

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"testing"
	"time"
)

func TestOnlyServersWithoutCredentialsAreQuoted(t *testing.T) {
	resp := &http.Response{StatusCode: 404, Status: "404 Quoted"}
	quoted := errors.New(`malformed HTTP response "quoted"`)
	wrapped := fmt.Errorf("quoted: %w", &net.OpError{Op: "dial", Net: "tcp", Err: errors.New("refused")})
	parse := func(raw string) *url.URL {
		u, err := url.Parse(raw)
		if err != nil {
			t.Fatal(err)
		}
		return u
	}
	open := NewClient(parse("http://host/path"), time.Second)
	if got := open.Describe(resp, []byte("quoted")); got != "404 Quoted: quoted" {
		t.Errorf("Describe = %q", got)
	}
	if got := open.Error(resp, quoted); got != quoted {
		t.Errorf("Error = %v", got)
	}
	for _, raw := range []string{"http://host/?key=1", "http://me:pw@host/", "http://token@host/"} {
		c := NewClient(parse(raw), time.Second)
		if got := c.Describe(resp, []byte("quoted")); !strings.HasPrefix(got, "404 Not Found (") || strings.Contains(strings.ToLower(got), "quoted") {
			t.Errorf("Describe = %q", got)
		}
		for _, tc := range []struct {
			err  error
			want string
		}{
			{quoted, "the server sent an invalid response"},
			{wrapped, "dial tcp: refused"},
			{fmt.Errorf("quoted: %w", io.ErrUnexpectedEOF), "the server closed the connection"},
			{fmt.Errorf("quoted: %w", context.DeadlineExceeded), "timed out"},
			{fmt.Errorf("quoted: %w", context.Canceled), "context canceled"},
			{&refusedRedirect{parse("http://host/"), parse("https://host/quoted")}, "refused a redirect to https on the same host (to use it, configure an https address)"},
			{&refusedRedirect{parse("http://host/"), parse("http://quoted/")}, "refused a redirect to another server"},
			{&refusedRedirect{parse("http://host/"), nil}, "refused a redirect to an invalid address"},
		} {
			if got := c.Error(resp, tc.err); got.Error() != tc.want || !errors.Is(got, tc.err) {
				t.Errorf("Error(%v) = %q, want %q", tc.err, got, tc.want)
			}
		}
	}
}
