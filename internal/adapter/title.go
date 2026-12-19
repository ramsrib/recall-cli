package adapter

import (
	"strings"
	"unicode/utf8"
)

func firstUserTitle(recs []Record) string {
	for _, r := range recs {
		if r.Role == "user" {
			if title := promptTitle(r.Text); title != "" {
				return title
			}
		}
	}
	return ""
}

func promptTitle(text string) string {
	return titleFromCleanText(cleanTranscriptText(text, true))
}

func titleFromCleanText(text string) string {
	words := strings.Fields(text)
	title := strings.Join(words, " ")
	const maxRunes = 80
	if utf8.RuneCountInString(title) <= maxRunes {
		return title
	}
	n, width := 0, 0
	for _, word := range words {
		width += utf8.RuneCountInString(word)
		if width >= maxRunes {
			break
		}
		n++
		width++ // space after this word
	}
	if n == 0 {
		return string([]rune(words[0])[:maxRunes-1]) + "…"
	}
	return strings.Join(words[:n], " ") + "…"
}
