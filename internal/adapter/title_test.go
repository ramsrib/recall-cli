package adapter

import (
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestClaudeTitleUsesFirstRealPrompt(t *testing.T) {
	path := filepath.Join(t.TempDir(), "c1.jsonl")
	appendFile(t, path, `{"type":"user","isMeta":true,"message":{"role":"user","content":"Hidden metadata"}}
{"type":"user","isSidechain":true,"message":{"role":"user","content":"Background agent output"}}
{"type":"user","isCompactSummary":true,"message":{"role":"user","content":"Compaction placeholder"}}
{"type":"user","message":{"role":"user","content":"<command-name>/clear</command-name>\n<command-message>clear</command-message>\n<command-args>--all</command-args>"}}
{"type":"user","message":{"role":"user","content":"<hook-output>only an injected hook</hook-output>"}}
{"type":"user","message":{"role":"user","content":"UserPromptSubmit hook success: more injected text"}}
{"type":"user","message":{"role":"user","content":"<pasted-content path=\"example\">a full pasted document</pasted-content>"}}
{"type":"user","message":{"role":"user","content":[{"type":"tool_result","content":"Tool result as user"},{"type":"thinking","thinking":"Hidden thinking"}]}}
{"type":"user","message":{"role":"user","content":[{"type":"text","text":"<system-reminder>Some injected text</system-reminder>"},{"type":"text","text":"Review\t  the\n migration plan <paste>skip the paste</paste> for this release."}]}}
{"type":"user","message":{"role":"user","content":"Another prompt should never become the title."}}
`)
	sf := SessionFile{Path: path, Source: "claude"}
	info, err := ReadInfo(sf)
	if err != nil || info.Title != "Review the migration plan for this release." {
		t.Fatalf("derived title = %q (%v)", info.Title, err)
	}
	appendFile(t, path, `{"type":"ai-title","aiTitle":"Explicit Claude title"}`+"\n")
	info, err = ReadInfo(sf)
	if err != nil || info.Title != "Explicit Claude title" {
		t.Fatalf("explicit title = %q (%v)", info.Title, err)
	}
}

func TestPromptTitleUsesRuneAndWordBoundaries(t *testing.T) {
	prefix := strings.TrimSpace(strings.Repeat("café ", 15))
	got := promptTitle(prefix + "\n migration")
	if want := prefix + "…"; got != want || utf8.RuneCountInString(got) > 80 {
		t.Fatalf("title = %q, want %q", got, want)
	}
	got = promptTitle(strings.Repeat("界", 95))
	if utf8.RuneCountInString(got) != 80 || !strings.HasSuffix(got, "…") {
		t.Fatalf("one long word = %q", got)
	}
}
