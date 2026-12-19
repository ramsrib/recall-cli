package adapter

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

func writeMemoryFixture(t *testing.T, home, rel, content string) string {
	t.Helper()
	path := filepath.Join(home, rel)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestDiscoverMemory(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	var want []SessionFile
	for _, rel := range []string{
		".claude/projects/-Users-test-recall-cli/memory/MEMORY.md",
		".claude/projects/-Users-test-recall-cli/memory/nested/fact.md",
		".claude/projects/another-project/memory/another.md",
		".codex/memories/root.md",
		".codex/memories/nested/deep/fact.md",
	} {
		path := writeMemoryFixture(t, home, rel, "Curated note")
		want = append(want, SessionFile{Path: path, Source: Memory})
	}
	for _, rel := range []string{
		".claude/projects/-Users-test-recall-cli/readme.md",
		".claude/projects/-Users-test-recall-cli/nested/memory/wrong-root.md",
		".claude/projects/-Users-test-recall-cli/memory/.hidden.md",
		".claude/projects/-Users-test-recall-cli/memory/.hidden/fact.md",
		".claude/projects/.hidden/memory/fact.md",
		".claude/projects/-Users-test-recall-cli/memory/fact.md.bak",
		".codex/goals_1.sqlite",
		".codex/state_5.sqlite",
		".codex/other/note.md",
		".codex/memories/state_5.sqlite",
		".codex/memories/nested/goals_1",
		".codex/memories/nested/fact.txt",
		".codex/memories/.hidden.md",
		".codex/memories/nested/.hidden/fact.md",
	} {
		writeMemoryFixture(t, home, rel, "Ignored fixture")
	}
	disc, err := Discover()
	if err != nil {
		t.Fatal(err)
	}
	defer disc.Close()
	files := disc.Files
	sortPaths := func(files []SessionFile) {
		slices.SortFunc(files, func(a, b SessionFile) int { return strings.Compare(a.Path, b.Path) })
	}
	sortPaths(files)
	sortPaths(want)
	if !slices.Equal(files, want) {
		t.Fatalf("discovered %+v, want %+v", files, want)
	}
}

func TestParseMemoryMetadata(t *testing.T) {
	tests := []struct {
		name, rel, input, title, text, id, project string
	}{
		{
			name:    "heading takes precedence over frontmatter name",
			rel:     ".claude/projects/-Users-test-recall-cli/memory/nested/fact.md",
			input:   "---\r\nname: saved name\r\ndescription: \"Reason: keep this fact\"\r\ntype: project\r\n---\r\n## Detail\r\n# Curated fact\r\n# Later heading\r\n",
			title:   "Curated fact",
			text:    "Reason: keep this fact\n\n## Detail\r\n# Curated fact\r\n# Later heading\r\n",
			id:      "claude/-Users-test-recall-cli/nested/fact.md",
			project: "-Users-test-recall-cli",
		},
		{
			name:    "frontmatter name and description already in body",
			rel:     ".codex/memories/nested/fact.md",
			input:   "---\nname: 'User''s note'\ndescription: Existing detail\n---\nExisting detail\n",
			title:   "User's note",
			text:    "Existing detail\n",
			id:      "codex/nested/fact.md",
			project: "codex-memories",
		},
		{
			name:    "folded description",
			rel:     ".codex/memories/nested/release.md",
			input:   "---\nname: \"Release note\" # title\ndescription: >-\n  Configure the environment\n  before deployment.\ntype: project\n---\nDeployment steps.\n",
			title:   "Release note",
			text:    "Configure the environment before deployment.\n\nDeployment steps.\n",
			id:      "codex/nested/release.md",
			project: "codex-memories",
		},
		{
			name:    "filename fallback and unclosed frontmatter",
			rel:     ".codex/memories/deploy_notes-v2.md",
			input:   "---\nA horizontal rule above this note.",
			title:   "deploy notes v2",
			text:    "---\nA horizontal rule above this note.",
			id:      "codex/deploy_notes-v2.md",
			project: "codex-memories",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := writeMemoryFixture(t, t.TempDir(), tt.rel, tt.input)
			stamp := time.Unix(1_800_000_000, 0)
			if err := os.Chtimes(path, stamp, stamp); err != nil {
				t.Fatal(err)
			}
			recs, err := parseMemory(path)
			want := Record{
				Source: Memory, SessionID: tt.id, Project: tt.project, Title: tt.title,
				Timestamp: stamp.Unix(), Role: Memory, Text: tt.text,
			}
			if err != nil || !slices.Equal(recs, []Record{want}) {
				t.Fatalf("parseMemory = %+v (%v), want %+v", recs, err, want)
			}
			info, err := ReadInfo(SessionFile{Path: path, Source: Memory})
			wantInfo := Info{
				SessionID: tt.id, Project: tt.project, Title: tt.title,
				FirstTs: stamp.Unix(), LastTs: stamp.Unix(), Mode: "interactive", MsgCount: 1,
			}
			if err != nil || info != wantInfo {
				t.Fatalf("ReadInfo = %+v (%v), want %+v", info, err, wantInfo)
			}
		})
	}
}

func TestParseFromReplacesMemory(t *testing.T) {
	path := writeMemoryFixture(t, t.TempDir(), ".codex/memories/fact.md", "Original memory")
	sf := SessionFile{Path: path, Source: Memory}
	recs, cur, err := ParseFrom(sf, Cursor{})
	if err != nil || len(recs) != 1 || recs[0].Text != "Original memory" {
		t.Fatalf("fresh parse = %+v (%v)", recs, err)
	}
	id := recs[0].SessionID
	appendFile(t, path, "\nAppended detail")
	for _, prior := range []Cursor{cur, {Offset: 1}} {
		if _, _, err := ParseFrom(sf, prior); !errors.Is(err, ErrRewritten) {
			t.Fatalf("parse with cursor %+v = %v, want ErrRewritten", prior, err)
		}
	}
	recs, _, err = ParseFrom(sf, Cursor{})
	if err != nil || len(recs) != 1 || recs[0].Text != "Original memory\nAppended detail" || recs[0].SessionID != id {
		t.Fatalf("replacement parse = %+v (%v)", recs, err)
	}
	for _, blank := range []string{"", " \t\r\n", "---\nname: note\ndescription: No body\n---\n\n"} {
		if err := os.WriteFile(path, []byte(blank), 0o600); err != nil {
			t.Fatal(err)
		}
		recs, cur, err = ParseFrom(sf, Cursor{})
		if err != nil || recs != nil || cur == (Cursor{}) {
			t.Fatalf("blank parse = %+v, %+v (%v), input %q", recs, cur, err, blank)
		}
	}
}

func TestMemoryPathsAndIDs(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	prefix := ".codex/memories/" + strings.Repeat("long-directory/", 8)
	pathA := writeMemoryFixture(t, home, prefix+"a/fact.md", "First fact")
	pathB := writeMemoryFixture(t, home, prefix+"b/fact.md", "Second fact")
	idA, _ := memoryLocation(pathA)
	idB, _ := memoryLocation(pathB)
	movedID, _ := memoryLocation(filepath.Join(t.TempDir(), prefix+"a/fact.md"))
	if idA == idB || idA != movedID || len(idA) > 80 || len(idB) > 80 {
		t.Fatalf("unstable, long, or duplicate memory IDs: %q %q %q", idA, idB, movedID)
	}
	if EligibleJSONLPath(pathA, Memory) || Mode(pathA, Memory) != "interactive" {
		t.Fatal("unexpected path eligibility or mode for memory")
	}
	exists := TranscriptChecker()
	if !exists(pathA, Memory) {
		t.Fatal("existing memory path was filtered")
	}
	if err := os.Remove(pathA); err != nil {
		t.Fatal(err)
	}
	if exists(pathA, Memory) {
		t.Fatal("deleted memory path still exists")
	}
}

func TestMemoryQuotedDescriptionAndFencedHeading(t *testing.T) {
	home := t.TempDir()
	quoted := writeMemoryFixture(t, home, ".claude/projects/p/memory/feedback_allow.md",
		"---\nname: allow-not-configure\ndescription: \"So I can allow X\" means remove what blocks X, never change settings\n---\n\nAlways remove blockers.\n")
	recs, err := Parse(SessionFile{Path: quoted, Source: Memory})
	if err != nil || len(recs) != 1 {
		t.Fatalf("parse quoted description = %+v (%v)", recs, err)
	}
	if !strings.Contains(recs[0].Text, "means remove what blocks X") {
		t.Fatalf("description truncated: %q", recs[0].Text)
	}

	fenced := writeMemoryFixture(t, home, ".claude/projects/p/memory/ref_token.md",
		"---\nname: Mentes CLI token\n---\n\n```yaml\n# base_url: https://api.example.test/v1\nkey: value\n```\n")
	recs, err = Parse(SessionFile{Path: fenced, Source: Memory})
	if err != nil || len(recs) != 1 {
		t.Fatalf("parse fenced heading = %+v (%v)", recs, err)
	}
	if recs[0].Title != "Mentes CLI token" {
		t.Fatalf("fenced comment became title: got %q, want %q", recs[0].Title, "Mentes CLI token")
	}

	rules := writeMemoryFixture(t, home, ".codex/memories/hr.md", "---\nPlain paragraph between horizontal rules.\n---\nMore body.\n")
	recs, err = Parse(SessionFile{Path: rules, Source: Memory})
	if err != nil || len(recs) != 1 || !strings.Contains(recs[0].Text, "Plain paragraph between horizontal rules.") {
		t.Fatalf("horizontal rule misread as frontmatter: %+v (%v)", recs, err)
	}
}
