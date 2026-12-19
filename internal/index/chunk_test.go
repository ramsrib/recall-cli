package index

import (
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/ramsrib/recall-cli/internal/adapter"
	"github.com/ramsrib/recall-cli/internal/store"
)

func TestSplitTextPrefersCleanBoundaries(t *testing.T) {
	// Each earlier break outranks the ones to its right.
	body := strings.Repeat("word ", 13) + "paragraph\n\nline\nsentence! nearby words follow"
	for _, tc := range []struct{ name, text, suffix string }{
		{"paragraph", body, "paragraph"},
		{"paragraph at limit", "early line\n" + strings.Repeat("x", 89) + "\n\nrest", strings.Repeat("x", 89)},
		{"line", strings.Replace(body, "\n\n", "\n", 1), "line"},
		{"sentence", strings.ReplaceAll(body, "\n", " "), "sentence!"},
		{"word", strings.ReplaceAll(strings.ReplaceAll(body, "\n", " "), "!", ""), "nearby"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pieces := splitText(tc.text, 100)
			if len(pieces) < 2 || !strings.HasSuffix(pieces[0], tc.suffix) {
				t.Fatalf("splitText = %q, want first piece ending in %q", pieces, tc.suffix)
			}
		})
	}
}

func TestSplitTextOverlapAndHardCuts(t *testing.T) {
	const word = "masterblaster-mentes"
	var words []string
	for i := range 180 {
		words = append(words, word+string(rune('一'+i)))
	}
	pieces := splitText(strings.Join(words, "\u2003"), maxChunkRunes)
	if len(pieces) < 2 {
		t.Fatal("expected overlapping chunks")
	}
	covered := 0
	for _, piece := range pieces {
		part := strings.Fields(piece)
		start := slices.Index(words, part[0])
		end := start + len(part)
		length := utf8.RuneCountInString(piece)
		if length > maxChunkRunes || start < 0 || end > len(words) ||
			!slices.Equal(part, words[start:end]) || end <= covered ||
			(covered > 0 && (start >= covered ||
				utf8.RuneCountInString(strings.Join(words[start:covered], "\u2003")) > chunkOverlapRunes)) {
			t.Fatalf("invalid chunk range [%d:%d] after %d words (%d runes)", start, end, covered, length)
		}
		covered = end
	}
	if covered != len(words) {
		t.Fatalf("covered %d of %d words", covered, len(words))
	}

	token := strings.Repeat("界", 3*maxChunkRunes+1)
	if chunks := splitText(token, maxChunkRunes); len(chunks) != 4 || strings.Join(chunks, "") != token {
		t.Fatalf("hard cuts produced %d chunks or damaged the token", len(chunks))
	}
	if got := splitText(" \t\n", maxChunkRunes); got != nil {
		t.Fatalf("blank split = %q", got)
	}
	if got := splitText("  literal\x00text \n", maxChunkRunes); !slices.Equal(got, []string{"literal\x00text"}) {
		t.Fatalf("short split = %q", got)
	}
}

func TestChunkRecordsPairsOnlyAdjacentShortTurnsInOneSession(t *testing.T) {
	question := strings.Repeat("界", shortUserTurnRunes)
	long := question + "?"
	recs := []adapter.Record{
		{SessionID: "one", Role: "user", Text: " " + question + " "},
		{SessionID: "one", Role: "assistant", Text: " answer ", Timestamp: 2, Project: "/tmp/demo", Title: "Example"},
		{SessionID: "one", Role: "user", Text: long},
		{SessionID: "one", Role: "assistant", Text: "own chunk"},
		{SessionID: "one", Role: "user", Text: "different session"},
		{SessionID: "two", Role: "assistant", Text: "other answer"},
		{SessionID: "two", Role: "user", Text: "unanswered\x00question"},
	}
	chunks := chunkRecords(recs)
	var texts []string
	for _, c := range chunks {
		texts = append(texts, c.Text)
	}
	want := []string{question + "\n\nanswer", long, "own chunk",
		"different session", "other answer", "unanswered\x00question"}
	if !slices.Equal(texts, want) {
		t.Fatalf("chunk texts = %q, want %q", texts, want)
	}
	if c := chunks[0]; c.Role != "assistant" || c.Ts != 2 || c.SessionID != "one" ||
		c.Project != "/tmp/demo" || c.Title != "Example" {
		t.Fatalf("paired metadata = %+v", c)
	}
	if chunks[len(chunks)-1].Role != "user" {
		t.Fatal("unanswered user role changed")
	}

	recs[1].Text = strings.Repeat("answer words ", maxChunkRunes)
	chunks = chunkRecords(recs[:2])
	if len(chunks) < 2 || !strings.HasPrefix(chunks[0].Text, question+"\n\nanswer words") {
		t.Fatal("first chunk of the long reply should contain the question and the start of the answer")
	}
}

func TestFormatEmbedInput(t *testing.T) {
	const body = "body\x00text\n"
	c := store.PendingChunk{Project: "/work/project/", Title: "Session title", Role: "assistant", Text: body}
	if got := formatEmbedInput(c); got != body {
		t.Fatalf("embedding input = %q, want bare %q", got, body)
	}
}
