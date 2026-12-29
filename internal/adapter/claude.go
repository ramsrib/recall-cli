package adapter

import (
	"encoding/json"
	"strings"
)

type claudeLine struct {
	Type             string         `json:"type"`
	AiTitle          string         `json:"aiTitle"`
	CustomTitle      string         `json:"customTitle"`
	AgentName        string         `json:"agentName"`
	SessionID        string         `json:"sessionId"`
	Cwd              string         `json:"cwd"`
	Timestamp        string         `json:"timestamp"`
	Message          *claudeMessage `json:"message"`
	IsMeta           bool           `json:"isMeta"`
	IsCompactSummary bool           `json:"isCompactSummary"`
	IsSidechain      bool           `json:"isSidechain"`
}

type claudeMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

func parseClaude(ls *lines, cur Cursor) ([]Record, Cursor, error) {
	var recs []Record
	next := cur
	err := ls.each(func(line []byte) {
		var l claudeLine
		err := json.Unmarshal(line, &l)
		ts := parseISO(l.Timestamp)
		next.LastTs = max(next.LastTs, ts) // an event counts even if its message has another shape
		if err != nil {
			return
		}
		if next.SessionID == "" {
			next.SessionID = l.SessionID
		}
		if next.Project == "" {
			next.Project = l.Cwd
		}
		if next.Ts == 0 {
			next.Ts = ts
		}
		switch l.Type {
		case "custom-title":
			if title := strings.TrimSpace(l.CustomTitle); title != "" {
				next.Title = title
				next.CustomTitle = true
			}
			return
		case "ai-title":
			if !next.CustomTitle {
				if title := strings.TrimSpace(l.AiTitle); title != "" {
					next.Title = title
				}
			}
			return
		case "agent-name":
			if next.Title == "" {
				if name := strings.TrimSpace(l.AgentName); name != "" {
					next.Title = name
				}
			}
			return
		}
		if (l.Type != "user" && l.Type != "assistant") || l.Message == nil {
			return
		}
		if l.IsMeta || l.IsSidechain {
			return
		}
		user := l.Message.Role == "user"
		titleCandidate := next.Title == "" && next.PromptTitle == "" && l.Type == "user" && user && !l.IsCompactSummary
		text, prompt := extractClaudeContent(l.Message.Content, user, titleCandidate)
		if strings.TrimSpace(text) == "" {
			return
		}
		if titleCandidate {
			next.PromptTitle = titleFromCleanText(prompt)
		}
		recs = append(recs, Record{
			Source:    SourceClaude,
			SessionID: l.SessionID,
			Project:   l.Cwd,
			Timestamp: ts,
			Role:      l.Message.Role,
			Text:      text,
		})
	})
	for i := range recs {
		recs[i].Title = next.Title
	}
	return recs, next, err
}

// extractClaudeContent returns searchable text and the plain text eligible
// for use as a title. Thinking only contributes searchable text.
func extractClaudeContent(raw json.RawMessage, user, titleCandidate bool) (text, prompt string) {
	if len(raw) == 0 {
		return "", ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		if titleCandidate {
			prompt = cleanTranscriptText(s, true)
		}
		if user {
			s = cleanUserText(s)
		}
		return s, prompt
	}
	var blocks []struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		Thinking string `json:"thinking"`
	}
	if json.Unmarshal(raw, &blocks) != nil {
		return "", ""
	}
	var parts, plain []string
	for _, b := range blocks {
		switch b.Type {
		case "text":
			if titleCandidate {
				if cleaned := cleanTranscriptText(b.Text, true); cleaned != "" {
					plain = append(plain, cleaned)
				}
			}
			if user {
				b.Text = cleanUserText(b.Text)
			}
			if b.Text != "" {
				parts = append(parts, b.Text)
			}
		case "thinking":
			if b.Thinking != "" {
				parts = append(parts, b.Thinking)
			}
			// tool_use / tool_result intentionally skipped
		}
	}
	return strings.Join(parts, "\n"), strings.Join(plain, "\n")
}
