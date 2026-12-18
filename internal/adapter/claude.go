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
		if json.Unmarshal(line, &l) != nil {
			return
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
		titleCandidate := next.Title == "" && next.PromptTitle == "" && l.Type == "user" && l.Message.Role == "user" &&
			!l.IsMeta && !l.IsCompactSummary && !l.IsSidechain
		text, prompt := extractClaudeContent(l.Message.Content, titleCandidate)
		if strings.TrimSpace(text) == "" {
			return
		}
		if titleCandidate {
			next.PromptTitle = promptTitle(prompt)
		}
		recs = append(recs, Record{
			Source:    SourceClaude,
			SessionID: l.SessionID,
			Project:   l.Cwd,
			Timestamp: parseISO(l.Timestamp),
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
func extractClaudeContent(raw json.RawMessage, titleCandidate bool) (text, prompt string) {
	if len(raw) == 0 {
		return "", ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s, s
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
			if b.Text != "" {
				parts = append(parts, b.Text)
				if titleCandidate {
					plain = append(plain, b.Text)
				}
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
