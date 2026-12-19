package search

import (
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

const snippetRunes = 220

// snippetTerm is something to look for in a chunk: a word, or a token sequence.
type snippetTerm struct {
	tokens []string
	weight int
}

func snippetTerms(query string) []snippetTerm {
	clauses, hasContent := contentClauses(query)
	var out []snippetTerm
	seen := map[string]bool{}
	add := func(weight int, tokens ...string) {
		tokens = lowerAll(tokens)
		if key := strings.Join(tokens, " "); !seen[key] {
			seen[key] = true
			out = append(out, snippetTerm{tokens, weight})
		}
	}
	for _, c := range clauses {
		if c.quoted {
			add(1000, c.tokens...) // outweighs any number of single words
		} else if len(c.tokens) > 1 {
			add(1, c.tokens...)
		}
	}
	for _, c := range clauses {
		words := c.words()
		if !hasContent {
			words = c.tokens
		}
		for _, w := range words {
			add(1, w)
		}
	}
	return out
}

// find returns the end offset of the term if it matches at token i.
func (t snippetTerm) find(tokens []token, i int) (int, bool) {
	if len(t.tokens) > 1 {
		if !phraseAt(tokens, i, t.tokens) {
			return 0, false
		}
		return tokens[i+len(t.tokens)-1].end, true
	}
	want, got := t.tokens[0], tokens[i].text
	// Longer words also match inside a token, as in upgrade/upgrades.
	if got == want || utf8.RuneCountInString(want) >= 4 && strings.Contains(got, want) {
		return tokens[i].end, true
	}
	return 0, false
}

// stem approximates the index's stemming: rename and renaming share "renam".
// It returns "" for a phrase or a word too short to shorten safely.
func (t snippetTerm) stem() string {
	const n = 5
	if word := []rune(t.tokens[0]); len(t.tokens) == 1 && len(word) >= n {
		return string(word[:n])
	}
	return ""
}

// querySnippet returns up to maxRunes of text around the part that best matches
// the query, or the start of the text when no query term appears in it.
func querySnippet(text, query string, maxRunes int) string {
	runes := []rune(strings.Join(strings.Fields(text), " "))
	if len(runes) <= maxRunes {
		return string(runes)
	}

	type match struct{ term, start, end int }
	var matches []match
	terms := snippetTerms(query)
	tokens := tokenize(runes)
	for t, term := range terms {
		found := len(matches)
		for i := range tokens {
			if end, ok := term.find(tokens, i); ok {
				matches = append(matches, match{t, tokens[i].start, end})
			}
		}
		if stem := term.stem(); stem != "" && len(matches) == found {
			for _, tok := range tokens {
				if strings.HasPrefix(tok.text, stem) {
					matches = append(matches, match{t, tok.start, tok.end})
				}
			}
		}
	}
	sort.SliceStable(matches, func(i, j int) bool { return matches[i].start < matches[j].start })

	// Try a window around each match and keep the one covering the most
	// distinct terms. [first, last) is what trimming must not cut into.
	start, first, last, best := 0, 0, 0, 0
	for i, m := range matches {
		from := min(max(0, m.start-maxRunes/3), len(runes)-maxRunes)
		score, end := 0, m.start
		covered := map[int]bool{}
		for _, other := range matches[i:] {
			if other.start >= from+maxRunes {
				break
			}
			if other.end > from+maxRunes || covered[other.term] {
				continue
			}
			covered[other.term] = true
			score += terms[other.term].weight
			end = max(end, other.end)
		}
		if score > best {
			start, first, last, best = from, m.start, end, score
		}
	}

	end := start + maxRunes
	// Move each cut to a word boundary if one is close. A long unbroken token
	// has none, so it is cut where it is.
	slack := maxRunes / 4
	if start > 0 && !unicode.IsSpace(runes[start-1]) {
		for i := start; i < min(first, start+slack); i++ {
			if unicode.IsSpace(runes[i]) {
				start = i + 1
				break
			}
		}
	}
	if end < len(runes) && !unicode.IsSpace(runes[end]) {
		for i := end - 1; i >= max(last, end-slack); i-- {
			if unicode.IsSpace(runes[i]) {
				end = i
				break
			}
		}
	}
	out := strings.TrimSpace(string(runes[start:end]))
	if start > 0 {
		out = "…" + out
	}
	if end < len(runes) {
		out += "…"
	}
	return out
}
