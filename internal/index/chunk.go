package index

import (
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ramsrib/recall-cli/internal/adapter"
	"github.com/ramsrib/recall-cli/internal/store"
)

const (
	maxChunkRunes      = 1600
	chunkOverlapRunes  = 160
	shortUserTurnRunes = 120
)

func chunkRecords(recs []adapter.Record) []store.Chunk {
	var out []store.Chunk
	for i := 0; i < len(recs); i++ {
		r := recs[i]
		body := strings.TrimSpace(r.Text)
		if r.Role == "user" && utf8.RuneCountInString(body) <= shortUserTurnRunes && i+1 < len(recs) {
			reply := recs[i+1]
			if reply.Role == "assistant" && reply.SessionID == r.SessionID {
				body += "\n\n" + strings.TrimSpace(reply.Text)
				r = reply
				i++
			}
		}
		for _, piece := range splitText(body, maxChunkRunes) {
			out = append(out, store.Chunk{
				Source: r.Source, SessionID: r.SessionID, Project: r.Project,
				Title: r.Title, Ts: r.Timestamp, Role: r.Role, Text: piece,
			})
		}
	}
	return out
}

func splitText(s string, limit int) []string {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	if limit <= 0 || utf8.RuneCountInString(s) <= limit {
		return []string{s}
	}
	runes := []rune(s)
	var out []string
	for start := 0; start < len(runes); {
		end := min(start+limit, len(runes))
		if end < len(runes) {
			end = chunkEnd(runes, start, end)
		}
		out = append(out, strings.TrimSpace(string(runes[start:end])))
		if end == len(runes) {
			break
		}
		// Begin the overlap at a word start. Without one in range (a long
		// unbroken token), resume at the cut so every iteration advances.
		next := end
		for i := max(start+1, end-min(chunkOverlapRunes, limit/10)); i < end; i++ {
			if unicode.IsSpace(runes[i-1]) && !unicode.IsSpace(runes[i]) {
				next = i
				break
			}
		}
		for next < len(runes) && unicode.IsSpace(runes[next]) {
			next++
		}
		start = next
	}
	return out
}

// chunkEnd picks the highest-priority break within the last 35% of the window.
// For breaks of equal priority, keep the one closest to the size limit.
func chunkEnd(runes []rune, start, end int) int {
	line, sentence, word := 0, 0, 0
	for i := end; i >= start+(end-start)*65/100 && i > start; i-- {
		before, after := runes[i-1], runes[i]
		switch {
		case before == '\n' || after == '\n':
			if before == '\n' && (after == '\n' || i > start+1 && runes[i-2] == '\n') ||
				after == '\n' && i+1 < len(runes) && runes[i+1] == '\n' {
				return i
			}
			if line == 0 {
				line = i
			}
		case (before == '.' || before == '!' || before == '?') && after == ' ':
			if sentence == 0 {
				sentence = i
			}
		case word == 0 && (unicode.IsSpace(before) || unicode.IsSpace(after)):
			word = i
		}
	}
	for _, at := range []int{line, sentence, word} {
		if at > 0 {
			return at
		}
	}
	return end
}

func formatEmbedInput(c store.PendingChunk) string {
	// Keep chunk text bare for the embedder: Qwen3-Embedding is trained on bare
	// documents, and prepending a session's opening title to every chunk dilutes
	// later topics in long multi-topic sessions (measured on local 58-query eval).
	return c.Text
}
