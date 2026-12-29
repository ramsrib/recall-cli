package adapter

import (
	"database/sql"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/klauspost/compress/zstd"
)

func claudeMsg(role, text string) string {
	return `{"type":"` + role + `","sessionId":"s1","cwd":"/p","timestamp":"2026-10-10T00:00:00Z","message":{"role":"` + role + `","content":"` + text + `"}}` + "\n"
}

func appendFile(t *testing.T, path, s string) {
	t.Helper()
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := f.WriteString(s); err != nil {
		t.Fatal(err)
	}
}

func size(t *testing.T, path string) int64 {
	t.Helper()
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	return fi.Size()
}

func texts(recs []Record) []string {
	var out []string
	for _, r := range recs {
		out = append(out, r.Text)
	}
	return out
}

func TestParseFromResumesAppendedClaudeTranscript(t *testing.T) {
	path := filepath.Join(t.TempDir(), "s1.jsonl")
	sf := SessionFile{Path: path, Source: "claude"}
	appendFile(t, path, claudeMsg("user", "one")+`{"type":"ai-title","aiTitle":"First"}`+"\n"+claudeMsg("assistant", "two"))

	recs, cur, err := ParseFrom(sf, Cursor{})
	if err != nil || len(recs) != 2 || recs[0].Title != "First" || cur.Offset != size(t, path) {
		t.Fatalf("full parse: recs=%v cur=%+v err=%v", texts(recs), cur, err)
	}

	// The tail renames the session and adds one message; only that message comes back.
	appendFile(t, path, `{"type":"ai-title","aiTitle":"Second"}`+"\n"+claudeMsg("user", "three"))
	recs, next, err := ParseFrom(sf, cur)
	if err != nil || len(recs) != 1 || recs[0].Text != "three" || recs[0].Title != "Second" || next.Title != "Second" {
		t.Fatalf("tail parse: recs=%v next=%+v err=%v", texts(recs), next, err)
	}

	// The cursor a tail parse returns must equal the one a full parse would.
	_, full, _ := ParseFrom(sf, Cursor{})
	if next != full {
		t.Fatalf("tail cursor %+v != full cursor %+v", next, full)
	}
}

func TestParseFromLeavesPartialLastLine(t *testing.T) {
	path := filepath.Join(t.TempDir(), "s1.jsonl")
	sf := SessionFile{Path: path, Source: "claude"}
	appendFile(t, path, claudeMsg("user", "one"))
	_, cur, _ := ParseFrom(sf, Cursor{})

	line := claudeMsg("assistant", "two")
	appendFile(t, path, line[:20]) // a record caught mid-write
	recs, next, err := ParseFrom(sf, cur)
	if err != nil || len(recs) != 0 || next.Offset != cur.Offset {
		t.Fatalf("partial line was consumed: recs=%v next=%+v err=%v", texts(recs), next, err)
	}

	appendFile(t, path, line[20:])
	recs, _, err = ParseFrom(sf, next)
	if err != nil || len(recs) != 1 || recs[0].Text != "two" {
		t.Fatalf("completed line: recs=%v err=%v", texts(recs), err)
	}
}

func TestParseFromRejectsRewrittenFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "s1.jsonl")
	sf := SessionFile{Path: path, Source: "claude"}
	// Enough after the first message that a rewrite of it is far from the cursor.
	var tail string
	for range 200 {
		tail += claudeMsg("assistant", "filler")
	}
	appendFile(t, path, claudeMsg("user", "one")+tail)
	_, cur, _ := ParseFrom(sf, Cursor{})

	for name, content := range map[string]string{
		"early same-length rewrite": claudeMsg("user", "ONE") + tail + claudeMsg("user", "two"),
		"truncated":                 "",
	} {
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, _, err := ParseFrom(sf, cur); err != ErrRewritten {
			t.Fatalf("%s: err=%v, want ErrRewritten", name, err)
		}
	}
}

func TestParseFromKeepsCodexSessionContext(t *testing.T) {
	path := filepath.Join(t.TempDir(), "rollout-x.jsonl")
	sf := SessionFile{Path: path, Source: "codex"}
	msg := func(role, text string) string {
		return `{"type":"response_item","payload":{"type":"message","role":"` + role + `","content":[{"type":"input_text","text":"` + text + `"}]}}` + "\n"
	}
	appendFile(t, path, `{"type":"session_meta","payload":{"id":"c1","cwd":"/w","timestamp":"2026-10-10T00:00:00Z"}}`+"\n"+msg("user", "fix the bug"))
	_, cur, err := ParseFrom(sf, Cursor{})
	if err != nil || cur.Title != "fix the bug" {
		t.Fatalf("full parse: cur=%+v err=%v", cur, err)
	}

	// The tail has no session_meta; its records still need the session's id, cwd and title.
	appendFile(t, path, msg("assistant", "done"))
	recs, _, err := ParseFrom(sf, cur)
	if err != nil || len(recs) != 1 {
		t.Fatalf("tail parse: recs=%v err=%v", texts(recs), err)
	}
	if r := recs[0]; r.SessionID != "c1" || r.Project != "/w" || r.Title != "fix the bug" || r.Timestamp == 0 {
		t.Fatalf("tail record lost session context: %+v", r)
	}
}

func TestCompressedCodexDiscovery(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	paths := []string{
		".codex/archived_sessions/rollout-archived.jsonl.zst",
		".codex/sessions/2026/10/10/rollout-both.jsonl",
		".codex/sessions/2026/10/10/rollout-active.jsonl.zst",
	}
	for _, rel := range append(slices.Clone(paths),
		paths[1]+".zst", ".codex/sessions/history.jsonl.zst", ".claude/projects/session.jsonl.zst") {
		path := filepath.Join(home, rel)
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		appendFile(t, path, "")
	}
	want := make(map[string]bool, len(paths))
	for _, rel := range paths {
		want[filepath.Join(home, rel)] = true
	}

	disc, err := Discover()
	if err != nil {
		t.Fatal(err)
	}
	defer disc.Close()
	for _, sf := range disc.Files {
		if sf.Source != "codex" || !want[sf.Path] || !EligibleJSONLPath(sf.Path, sf.Source) {
			t.Errorf("unexpected or ineligible transcript: %+v", sf)
		}
		delete(want, sf.Path)
	}
	if len(want) != 0 {
		t.Errorf("missing transcripts: %v", want)
	}
	if EligibleJSONLPath(filepath.Join(home, paths[1]+".zst"), "codex") {
		t.Error("compressed duplicate is still eligible for the registry")
	}
}

func TestParseCompressedCodexRollout(t *testing.T) {
	const id = "12345678-1234-5678-9abc-0123456789ab"
	const prefix = `{"type":"session_meta","payload":{"cwd":"/w","source":"exec","timestamp":"2026-10-10T00:00:00Z"}}
{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"fix the bug"}]}}
`
	const tail = `{"type":"world_state","payload":{}}
{"type":"token_usage_record","payload":{}}
{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"fixed"}]}}
`
	plain := SessionFile{Path: filepath.Join(t.TempDir(), "rollout-2026-10-10T00-00-00-"+id+".jsonl"), Source: "codex"}
	compressed := SessionFile{Path: plain.Path + ".zst", Source: plain.Source}
	appendFile(t, plain.Path, prefix)
	_, cur, err := ParseFrom(plain, Cursor{})
	if err != nil {
		t.Fatal(err)
	}
	appendFile(t, plain.Path, tail)
	encoder, err := zstd.NewWriter(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer encoder.Close()
	if err := os.WriteFile(compressed.Path, encoder.EncodeAll([]byte(prefix+tail), nil), 0o600); err != nil {
		t.Fatal(err)
	}

	want, full, err := ParseFrom(plain, Cursor{})
	if err != nil || !slices.Equal(texts(want), []string{"fix the bug", "fixed"}) {
		t.Fatalf("plain parse: %v (%v)", texts(want), err)
	}
	if got, next, err := ParseFrom(compressed, Cursor{}); err != nil || next != full || !slices.Equal(got, want) {
		t.Fatalf("compressed parse: %v, cursor %+v (%v)", got, next, err)
	}
	if got, next, err := ParseFrom(compressed, cur); err != nil || next != full || !slices.Equal(got, want[1:]) {
		t.Fatalf("compressed tail: %v, cursor %+v (%v)", got, next, err)
	}
	if info, err := ReadInfo(compressed); err != nil || info.Mode != "exec" || info.SessionID != id {
		t.Fatalf("compressed metadata: %+v (%v)", info, err)
	}
}

func TestParseCodexKeepsFirstSessionMetaAndPerLineTimestamps(t *testing.T) {
	path := filepath.Join(t.TempDir(), "rollout-fork.jsonl")
	sf := SessionFile{Path: path, Source: SourceCodex}
	content := `{"timestamp":"2026-12-01T10:00:00Z","type":"session_meta","payload":{"id":"child-id","cwd":"/child","timestamp":"2026-12-01T10:00:00Z"}}
{"timestamp":"2026-12-01T10:05:00Z","type":"response_item","payload":{"type":"message","role":"developer","content":[{"type":"input_text","text":"skip system"}]}}
{"timestamp":"2026-12-01T10:05:00Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"first turn"}]}}
{"timestamp":"2026-12-01T10:06:00Z","type":"session_meta","payload":{"id":"parent-id","cwd":"/parent","timestamp":"2026-11-01T00:00:00Z"}}
{"timestamp":"2026-12-05T14:30:00Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"later reply"}]}}
`
	appendFile(t, path, content)

	recs, cur, err := ParseFrom(sf, Cursor{})
	if err != nil || len(recs) != 2 {
		t.Fatalf("parse fork: recs=%+v err=%v", recs, err)
	}
	if recs[0].SessionID != "child-id" || recs[0].Project != "/child" || recs[1].SessionID != "child-id" || recs[1].Project != "/child" {
		t.Fatalf("fork session overwritten by parent meta: %+v", recs)
	}
	if recs[0].Timestamp == recs[1].Timestamp || recs[1].Timestamp <= recs[0].Timestamp {
		t.Fatalf("expected distinct per-line timestamps, got %d and %d", recs[0].Timestamp, recs[1].Timestamp)
	}

	// Tail append with another session_meta must also preserve child-id.
	appendFile(t, path, `{"timestamp":"2026-12-06T00:00:00Z","type":"session_meta","payload":{"id":"other-parent","cwd":"/other","timestamp":"2026-10-01T00:00:00Z"}}`+"\n"+
		`{"timestamp":"2026-12-06T01:00:00Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"tail turn"}]}}`+"\n")
	tailRecs, _, err := ParseFrom(sf, cur)
	if err != nil || len(tailRecs) != 1 || tailRecs[0].SessionID != "child-id" || tailRecs[0].Timestamp <= recs[1].Timestamp {
		t.Fatalf("tail parse fork: %+v (%v)", tailRecs, err)
	}
}

func TestParseClaudeCustomTitleAgentNameAndBlocks(t *testing.T) {
	path := filepath.Join(t.TempDir(), "c-titles.jsonl")
	sf := SessionFile{Path: path, Source: SourceClaude}
	appendFile(t, path, `{"type":"agent-name","agentName":"bg-worker"}`+"\n"+
		`{"type":"assistant","sessionId":"s1","cwd":"/p","timestamp":"2026-12-01T00:00:00Z","message":{"role":"assistant","content":[{"type":"thinking","thinking":"deep thought"},{"type":"tool_use","text":"skip"},{"type":"text","text":"visible answer"}]}}`+"\n")
	recs, cur, err := ParseFrom(sf, Cursor{})
	if err != nil || len(recs) != 1 || recs[0].Title != "bg-worker" {
		t.Fatalf("agent-name parse: %+v (%v)", recs, err)
	}
	if recs[0].Text != "deep thought\nvisible answer" {
		t.Fatalf("content extraction = %q", recs[0].Text)
	}

	// custom-title overrides agent-name and ai-title, and a later ai-title must not clobber it.
	appendFile(t, path, `{"type":"ai-title","aiTitle":"Auto title"}`+"\n"+
		`{"type":"custom-title","customTitle":"Renamed session"}`+"\n"+
		`{"type":"ai-title","aiTitle":"Later auto title"}`+"\n"+
		claudeMsg("user", "follow-up"))
	tail, next, err := ParseFrom(sf, cur)
	if err != nil || len(tail) != 1 || tail[0].Title != "Renamed session" || next.Title != "Renamed session" || !next.CustomTitle {
		t.Fatalf("custom-title tail: %+v cur=%+v (%v)", tail, next, err)
	}
	_, full, _ := ParseFrom(sf, Cursor{})
	if next != full {
		t.Fatalf("tail cursor %+v != full cursor %+v", next, full)
	}
}

func TestModeClassifiesSubagentsAndExec(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		p := filepath.Join(dir, name)
		appendFile(t, p, body)
		return p
	}
	cases := []struct {
		name, source, body, want string
	}{
		{"codex-cli", SourceCodex, `{"type":"session_meta","payload":{"id":"1","source":"cli","originator":"codex-tui"}}` + "\n", "interactive"},
		{"codex-exec", SourceCodex, `{"type":"session_meta","payload":{"id":"2","source":"exec","originator":"codex_exec"}}` + "\n", "exec"},
		{"codex-subagent-obj", SourceCodex, `{"type":"session_meta","payload":{"id":"3","source":{"subagent":{"thread_spawn":{"parent_thread_id":"p1"}}},"thread_source":"subagent"}}` + "\n", "exec"},
		{"codex-subagent-only-obj", SourceCodex, `{"type":"session_meta","payload":{"id":"4","source":{"subagent":{"thread_spawn":{"parent_thread_id":"p1"}}}}}` + "\n", "exec"},
		{"claude-cli", SourceClaude, `{"type":"user","entrypoint":"cli"}` + "\n", "interactive"},
		{"claude-sdk", SourceClaude, `{"type":"user","entrypoint":"sdk-cli"}` + "\n", "exec"},
		{"claude-prompt-sdk", SourceClaude, `{"type":"user","promptSource":"sdk"}` + "\n", "exec"},
	}
	for _, tc := range cases {
		p := write(tc.name+".jsonl", tc.body)
		if got := Mode(p, tc.source); got != tc.want {
			t.Errorf("%s: Mode = %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestDiscoverMarksUnreadableRootIncompleteAndExcludesSidecars(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores chmod 000")
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	claudeRoot := filepath.Join(home, ".claude", "projects")
	codexDir := filepath.Join(home, ".codex", "sessions", "2026", "12", "17")
	for _, d := range []string{claudeRoot, codexDir} {
		if err := os.MkdirAll(d, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	appendFile(t, filepath.Join(codexDir, "rollout-ok.jsonl"), "")
	appendFile(t, filepath.Join(codexDir, "rollout-ok.mentes.jsonl"), "")
	if err := os.Chmod(claudeRoot, 0o000); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(claudeRoot, 0o700) })

	disc, err := Discover()
	if err != nil {
		t.Fatal(err)
	}
	defer disc.Close()
	if disc.Incomplete[SourceClaude] == nil {
		t.Fatalf("expected claude source marked incomplete on unreadable dir")
	}
	if disc.Incomplete[SourceCodex] != nil {
		t.Fatalf("unexpected codex incomplete: %v", disc.Incomplete[SourceCodex])
	}
	if len(disc.Files) != 1 || filepath.Base(disc.Files[0].Path) != "rollout-ok.jsonl" {
		t.Fatalf("discovered files = %+v, want only rollout-ok.jsonl", disc.Files)
	}
}

func TestAgySubagentModeClassification(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := filepath.Join(home, ".gemini", "antigravity-cli")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	db, err := sql.Open("sqlite", filepath.Join(dir, agyDatabase))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, q := range []string{
		`CREATE TABLE conversation_summaries (
			conversation_id TEXT PRIMARY KEY, title TEXT NOT NULL, workspace_uris TEXT NOT NULL,
			step_count INTEGER NOT NULL, last_modified_time DATETIME NOT NULL, last_user_input_time DATETIME NOT NULL,
			parent_conversation_id TEXT DEFAULT '', nesting_depth INTEGER DEFAULT 0)`,
		`CREATE VIRTUAL TABLE conversations_fts USING fts5(
			conversation_id UNINDEXED, chunk_index UNINDEXED, last_modified_time UNINDEXED,
			last_step_created_at UNINDEXED, user_body, agent_body)`,
		`INSERT INTO conversation_summaries VALUES
			('root-1', 'Main', '[]', 2, '2026-12-17 00:00:00Z', '2026-12-17 00:00:00Z', '', 0),
			('sub-1', 'Child', '[]', 1, '2026-12-17 00:00:00Z', '2026-12-17 00:00:00Z', 'root-1', 1)`,
	} {
		if _, err := db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	disc, err := Discover()
	if err != nil {
		t.Fatal(err)
	}
	defer disc.Close()
	modes := map[string]string{}
	for _, sf := range disc.Files {
		info, err := ReadInfo(sf)
		if err != nil {
			t.Fatal(err)
		}
		modes[info.SessionID] = info.Mode
	}
	if modes["root-1"] != "interactive" || modes["sub-1"] != "exec" {
		t.Fatalf("agy modes = %v, want root-1=interactive, sub-1=exec", modes)
	}
}

func TestParseTruncatedAndCorruptZstdCodexRolloutErrors(t *testing.T) {
	// Build a >256 KiB varied JSONL payload so zstd emits multiple blocks and
	// late corruption happens well after earlier lines have been decoded.
	var sb strings.Builder
	prefix := `{"timestamp":"2026-12-01T00:00:00Z","type":"session_meta","payload":{"id":"z1","cwd":"/w","timestamp":"2026-12-01T00:00:00Z"}}` + "\n" +
		`{"timestamp":"2026-12-01T00:00:05Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"initial prompt"}]}}` + "\n"
	sb.WriteString(prefix)
	for i := range 1500 {
		fmt.Fprintf(&sb, `{"timestamp":"2026-12-01T00:01:00Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"block payload %04d %x %x"}]}}`+"\n",
			i, i*7919+17, i*104729+31)
	}
	encoder, err := zstd.NewWriter(nil, zstd.WithEncoderCRC(true))
	if err != nil {
		t.Fatal(err)
	}
	defer encoder.Close()
	valid := encoder.EncodeAll([]byte(sb.String()), nil)
	emptyFrame := encoder.EncodeAll(nil, nil)
	corruptTail := slices.Clone(valid)
	corruptTail[len(corruptTail)-1] ^= 0xff

	// Compute a valid prefix cursor against a good compressed copy first.
	dir := t.TempDir()
	goodPath := filepath.Join(dir, "rollout-good.jsonl.zst")
	if err := os.WriteFile(goodPath, encoder.EncodeAll([]byte(prefix), nil), 0o600); err != nil {
		t.Fatal(err)
	}
	_, prefixCur, err := ParseFrom(SessionFile{Path: goodPath, Source: SourceCodex}, Cursor{})
	if err != nil || prefixCur.Offset == 0 {
		t.Fatalf("prefix cursor: %+v (%v)", prefixCur, err)
	}

	cases := map[string][]byte{
		"empty-file":   nil,
		"empty-frame":  emptyFrame,
		"short-header": valid[:3],
		"mid-frame":    valid[:len(valid)/2],
		"missing-tail": valid[:len(valid)-4],
		"corrupt-tail": corruptTail,
		"corrupt":      []byte("not a zstd stream at all"),
	}
	for name, data := range cases {
		path := filepath.Join(dir, "rollout-"+name+".jsonl.zst")
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
		sf := SessionFile{Path: path, Source: SourceCodex}
		if recs, _, err := ParseFrom(sf, Cursor{}); err == nil {
			t.Errorf("%s (full): ParseFrom unexpectedly succeeded with %d records", name, len(recs))
		}
		if recs, _, err := ParseFrom(sf, prefixCur); err == nil {
			t.Errorf("%s (resumed): ParseFrom unexpectedly succeeded with %d records", name, len(recs))
		}
		if _, err := ReadInfo(sf); err == nil {
			t.Errorf("%s: ReadInfo unexpectedly succeeded", name)
		}
	}
}

func TestParseClaudeIndexesRealTurns(t *testing.T) {
	path := filepath.Join(t.TempDir(), "s1.jsonl")
	sf := SessionFile{Path: path, Source: SourceClaude}
	appendFile(t, path, `{"type":"user","isMeta":true,"message":{"role":"user","content":"Metadata"}}
{"type":"user","isCompactSummary":true,"message":{"role":"user","content":"Compaction summary"}}
{"type":"user","isSidechain":true,"message":{"role":"user","content":"Sidechain prompt"}}
{"type":"assistant","isSidechain":true,"message":{"role":"assistant","content":"Sidechain answer"}}
{"type":"user","message":{"role":"user","content":"<system-reminder>Boilerplate only</system-reminder>"}}
{"type":"user","message":{"role":"user","content":[{"type":"text","text":"UserPromptSubmit hook success: generated"},{"type":"text","text":"Fix the build.\n<system-reminder>Boilerplate</system-reminder>\nRun all checks."}]}}
{"type":"assistant","message":{"role":"assistant","content":"<system-reminder>This is assistant prose.</system-reminder>"}}
{"type":"ai-title","aiTitle":"Explicit title","isMeta":true,"isCompactSummary":true,"isSidechain":true}
`)
	recs, cur, err := ParseFrom(sf, Cursor{})
	want := []string{"Compaction summary", "Fix the build.\nRun all checks.", "<system-reminder>This is assistant prose.</system-reminder>"}
	if got := texts(recs); err != nil || !slices.Equal(got, want) {
		t.Fatalf("Claude records = %q (%v), want %q", got, err, want)
	}
	if recs[0].Role != "user" || recs[1].Role != "user" || recs[2].Role != "assistant" {
		t.Fatalf("wrong record roles: %+v", recs)
	}
	if cur.PromptTitle != "Fix the build. Run all checks." || cur.Title != "Explicit title" ||
		recs[0].Title != cur.Title || recs[1].Title != cur.Title || recs[2].Title != cur.Title {
		t.Fatalf("wrong titles: cursor=%+v records=%+v", cur, recs)
	}
}

func TestUserContentBlocksCleanIndependently(t *testing.T) {
	const blocks = `[{"type":"text","text":"~~~xml\nKeep this example."},
{"type":"text","text":"<system-reminder>discard this</system-reminder>\n<environment_context>"},
{"type":"text","text":"Keep this prompt.</environment_context>\n<turn_aborted>discard this too</turn_aborted>"}]`
	for source, line := range map[string]string{
		SourceClaude: `{"type":"user","message":{"role":"user","content":` + blocks + `}}`,
		SourceCodex:  `{"type":"response_item","payload":{"type":"message","role":"user","content":` + blocks + `}}`,
	} {
		t.Run(source, func(t *testing.T) {
			sf := SessionFile{Path: filepath.Join(t.TempDir(), "session.jsonl"), Source: source}
			appendFile(t, sf.Path, strings.ReplaceAll(line, "\n", "")+"\n")
			recs, err := Parse(sf)
			want := []string{"~~~xml\nKeep this example.\n<environment_context>\nKeep this prompt.</environment_context>"}
			if got := texts(recs); err != nil || !slices.Equal(got, want) {
				t.Fatalf("records = %q (%v), want %q", got, err, want)
			}
			info, err := ReadInfo(sf)
			if err != nil || info.Title != "~~~xml Keep this example. <environment_context> Keep this…" {
				t.Fatalf("title = %q (%v)", info.Title, err)
			}
		})
	}
}

func TestIndexedSlashCommandsDoNotBecomeSessionTitles(t *testing.T) {
	const rawCommand = "<command-name>/loop</command-name><command-args>check the deploy</command-args>"
	for source, lines := range map[string]string{
		SourceClaude: claudeMsg("user", rawCommand) + claudeMsg("user", "Investigate stalls"),
		SourceCodex: `{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"` + rawCommand + `"}]}}` + "\n" +
			`{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Investigate stalls"}]}}` + "\n",
	} {
		t.Run(source, func(t *testing.T) {
			sf := SessionFile{Path: filepath.Join(t.TempDir(), "session.jsonl"), Source: source}
			appendFile(t, sf.Path, lines)
			recs, err := Parse(sf)
			if got := texts(recs); err != nil || !slices.Equal(got, []string{"/loop check the deploy", "Investigate stalls"}) {
				t.Fatalf("records = %q (%v)", got, err)
			}
			info, err := ReadInfo(sf)
			if err != nil || info.Title != "Investigate stalls" {
				t.Fatalf("title = %q (%v)", info.Title, err)
			}
		})
	}
}

func TestReadInfoKeepsFilteredClaudeSessionMetadata(t *testing.T) {
	sf := SessionFile{Path: filepath.Join(t.TempDir(), "different-id.jsonl"), Source: SourceClaude}
	appendFile(t, sf.Path, `{"type":"user","sessionId":"s1","cwd":"/p","timestamp":"invalid","isMeta":true,"message":{"role":"user","content":"Metadata"}}
{"type":"user","sessionId":"s2","cwd":"/other","timestamp":"2026-10-10T00:00:00Z","isSidechain":true,"message":{"role":"user","content":"Sidechain"}}
{"type":"user","sessionId":"s3","cwd":"/third","timestamp":"2026-10-10T00:00:10Z","message":{"role":"user","content":"<system-reminder>Boilerplate only</system-reminder>"}}
`)
	start := time.Date(2026, 10, 10, 0, 0, 0, 0, time.UTC).Unix()
	info, err := ReadInfo(sf)
	if err != nil || info.SessionID != "s1" || info.Project != "/p" || info.FirstTs != start || info.MsgCount != 0 {
		t.Fatalf("ReadInfo() = %+v (%v)", info, err)
	}

	sf.Path = filepath.Join(t.TempDir(), "empty.jsonl")
	appendFile(t, sf.Path, claudeMsg("user", "<system-reminder>Boilerplate only</system-reminder>"))
	info, err = ReadInfo(sf)
	if err != nil || info.SessionID != "s1" || info.Project != "/p" || info.FirstTs != start || info.MsgCount != 0 {
		t.Fatalf("ReadInfo() with only cleaned prompts = %+v (%v)", info, err)
	}
}

func TestCodexUsesOuterSessionTimestamp(t *testing.T) {
	for name, payloadTimestamp := range map[string]string{
		"absent":  "",
		"invalid": `,"timestamp":"invalid"`,
	} {
		t.Run(name, func(t *testing.T) {
			sf := SessionFile{Path: filepath.Join(t.TempDir(), "rollout-x.jsonl"), Source: SourceCodex}
			appendFile(t, sf.Path, `{"type":"session_meta","timestamp":"2026-10-10T00:00:00Z","payload":{"id":"c1","cwd":"/w"`+payloadTimestamp+`}}
{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Investigate stalls"}]}}
`)
			start := time.Date(2026, 10, 10, 0, 0, 0, 0, time.UTC).Unix()
			recs, cur, err := ParseFrom(sf, Cursor{})
			if err != nil || len(recs) != 1 || recs[0].Timestamp != start || cur.Ts != start {
				t.Fatalf("records = %+v, cursor = %+v (%v)", recs, cur, err)
			}
		})
	}
}

func TestMergeAgyRecordsKeepsTheOrderOfBothLists(t *testing.T) {
	// "user@3: text" is a prompt that history.jsonl has at minute 3. "user#2@3: text"
	// is alone in FTS row 2, whose last step was at minute 3, and "user#2@3/reply: text"
	// shares that row with a reply. "user<3: text" was not written after minute 3,
	// and texts without a time not after minute 100.
	parse := func(lines ...string) (records []agyRecord) {
		for _, line := range lines {
			role, text, _ := strings.Cut(line, ": ")
			role, reply, _ := strings.Cut(role, "/")
			minutes := func(s string) int64 {
				f, err := strconv.ParseFloat(s, 64)
				if err != nil {
					t.Fatal(err)
				}
				return int64(f * float64(time.Minute))
			}
			name, at, timed := strings.Cut(role, "@")
			name, index, inRow := strings.Cut(name, "#")
			name, latest, bounded := strings.Cut(name, "<")
			r := newAgyRecord(name, text)
			r.latest = minutes("100")
			switch {
			case inRow:
				n, _ := strconv.Atoi(index)
				r.row = &agyRow{index: int64(n), step: minutes(at), user: r.words, agent: reply}
				if name == "assistant" {
					r.row.user, r.row.agent = reply, r.words
				}
				r.latest = r.row.step
			case timed:
				r.sent = minutes(at)
				r.latest = r.sent
			case bounded:
				r.latest = minutes(latest)
			}
			records = append(records, r)
		}
		return records
	}
	for name, tc := range map[string]struct {
		first, second []agyRecord
		want          string
	}{
		"replies follow their prompts": {
			parse("user@1: one", "user@5: two"),
			parse("user: one", "assistant: first", "user: two", "assistant: second"),
			"one, first, two, second",
		},
		"a reply stays with its prompt": {
			parse("user@1: one", "user@2: two", "user@9: three"),
			parse("user<3: one", "assistant<3: first"),
			"one, first, two, three",
		},
		"newer prompts go last": {
			parse("user: one", "assistant: first"), parse("user: one", "user: two"), "one, first, two",
		},
		"a text can hold several": {
			parse("user: one\nand two", "assistant: first"),
			parse("user: one", "user: and  two", "user: three"),
			"one\nand two, first, three",
		},
		"part of a word is another text": {parse("user: great"), parse("user: eat"), "great, eat"},
		"roles differ":                   {parse("user: yes"), parse("user: yes", "assistant: yes"), "yes, yes"},
		"repeated text":                  {parse("user: go", "assistant: a", "user: go"), parse("user: go", "user: go"), "go, a, go"},
		"repeated once more":             {parse("user@1: go", "assistant: a"), parse("user@1: go", "user@9: go"), "go, a, go"},
		"a line of an older text":        {parse("user<3: please\ngo on", "assistant<3: a"), parse("user@9: go on"), "please\ngo on, a, go on"},
		"part of a line":                 {parse("user: please go on", "assistant: a"), parse("user: go on"), "please go on, a, go on"},
		"a line of another prompt":       {parse("user@1: please\ngo on"), parse("user@1: please\ngo on", "user@2: go on"), "please\ngo on, go on"},
		"a line that was sent before":    {parse("user#1@9: please\ngo on"), parse("user@5: go on", "user@9: please\ngo on"), "go on, please\ngo on"},
		"repeated soon after":            {parse("user@1: go"), parse("user@1.5: go"), "go, go"},
		"repeated in FTS":                {parse("user#1@1: go", "user#2@1.5: go"), parse("user#1@1: go", "user#3@2: go"), "go, go, go"},
		"repeated turn in FTS":           {parse("user#1@1/a: go", "assistant#1@1/go: a"), parse("user#2@1.5/a: go", "assistant#2@1.5/go: a"), "go, a, go, a"},
		"same number, another turn":      {parse("user#1@1/a: go", "assistant#1@1/go: a"), parse("user#1@1.5/b: go", "assistant#1@1.5/go: b"), "go, a, go, b"},
		"a row that grew":                {parse("user#1@1: go"), parse("user#1@5/a: go", "assistant#1@5/go: a"), "go, a"},
		"one prompt on two clocks":       {parse("user#1@1: go"), parse("user@0.98: go"), "go"},
		"repeated across sources later":  {parse("user#2@9: go"), parse("user@1: go"), "go, go"},
		"repeated across sources":        {parse("user#1@1: go"), parse("user@1.5: go"), "go, go"},
		"during a long turn":             {parse("user#1@9/a: go", "assistant#1@9/go: a"), parse("user@1: go"), "go, a"},
		"nothing in one":                 {nil, parse("user: one"), "one"},
		"nothing in another":             {parse("user: one"), nil, "one"},
		// Nothing in common, so only the times tell.
		"newer prompt": {parse("user<3: one", "assistant<3: first"), parse("user@9: two"), "one, first, two"},
		"older prompt": {parse("user@5: two", "assistant: second"), parse("user@1: one"), "one, two, second"},
		"in between":   {parse("user@1: one", "assistant: first", "user@9: three"), parse("user@5: two"), "one, first, two, three"},
		"between rows": {parse("user#1@1: one", "user#2@9: three"), parse("user@5: two"), "one, two, three"},
		"replies":      {parse("user@1: one", "user@8: two"), parse("assistant#1@2: first", "assistant#2@9: second"), "one, first, two, second"},
		"late reply":   {parse("user@1: one", "assistant#1@2: first", "assistant#3@9: third"), parse("assistant#2@5: second"), "one, first, second, third"},
		"older list":   {parse("user<9: two", "assistant<9: second"), parse("user<3: one", "assistant<3: first"), "one, first, two, second"},
		"newer list":   {parse("user<3: one", "assistant<3: first"), parse("user<9: two", "assistant<9: second"), "one, first, two, second"},
		"only replies": {parse("assistant<9: first", "assistant<9: second"), parse("user@1: one", "user@9: two"), "one, two, first, second"},
	} {
		var got []string
		for _, r := range mergeAgyRecords(tc.first, tc.second) {
			got = append(got, r.Text)
		}
		if got := strings.Join(got, ", "); got != tc.want {
			t.Errorf("%s: got %q, want %q", name, got, tc.want)
		}
	}
}
