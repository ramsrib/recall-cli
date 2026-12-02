package embed

import "testing"

func TestBareOllamaHostDefaultsToPort11434(t *testing.T) {
	for host, want := range map[string]string{
		"127.0.0.1":           "http://127.0.0.1:11434",
		"localhost":           "http://localhost:11434",
		"[::1]":               "http://[::1]:11434",
		"::1":                 "http://[::1]:11434",
		"localhost:12345":     "http://localhost:12345",
		"https://example.org": "https://example.org",
	} {
		t.Setenv("OLLAMA_HOST", host)
		c := New(DefaultModel)
		if err := c.Validate(); err != nil || c.Host() != want || c.endpoint != want+"/api/embed" {
			t.Errorf("OLLAMA_HOST %q: host %q, endpoint %q, error %v; want %q", host, c.Host(), c.endpoint, err, want)
		}
	}
}
