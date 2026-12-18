package adapter

import (
	"encoding/json"
	"strings"
)

type codexLine struct {
	Timestamp string          `json:"timestamp"`
	Type      string          `json:"type"`
	Payload   json.RawMessage `json:"payload"`
}

type codexMeta struct {
	ID        string `json:"id"`
	Timestamp string `json:"timestamp"`
	Cwd       string `json:"cwd"`
}

type codexMessage struct {
	Type    string `json:"type"` // want "message"
	Role    string `json:"role"`
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
}

func parseCodex(ls *lines, cur Cursor) ([]Record, Cursor, error) {
	var recs []Record
	next := cur
	// Forked rollouts carry a second session_meta line for the parent thread.
	// Keep only the first session_meta so the fork retains its own ID and metadata.
	seenMeta := cur.Offset > 0 && (cur.SessionID != "" || cur.Project != "" || cur.Ts != 0)
	err := ls.each(func(line []byte) {
		var l codexLine
		if json.Unmarshal(line, &l) != nil {
			return
		}
		switch l.Type {
		case "session_meta":
			if seenMeta {
				return
			}
			var m codexMeta
			if json.Unmarshal(l.Payload, &m) == nil {
				seenMeta = true
				next.SessionID, next.Project, next.Ts = m.ID, m.Cwd, parseISO(m.Timestamp)
			}
		case "response_item":
			var m codexMessage
			if json.Unmarshal(l.Payload, &m) != nil || m.Type != "message" {
				return
			}
			if m.Role != "user" && m.Role != "assistant" { // skip developer/system
				return
			}
			var parts []string
			for _, c := range m.Content {
				if c.Text != "" {
					parts = append(parts, c.Text)
				}
			}
			text := strings.Join(parts, "\n")
			if strings.TrimSpace(text) == "" {
				return
			}
			ts := parseISO(l.Timestamp)
			if ts == 0 {
				ts = next.Ts
			}
			recs = append(recs, Record{
				Source:    SourceCodex,
				SessionID: next.SessionID,
				Project:   next.Project,
				Timestamp: ts,
				Role:      m.Role,
				Text:      text,
			})
		}
	})

	// Codex has no ai-title; derive one from the first "real" user message
	// (skip injected AGENTS.md / instruction blocks). Once found it sticks, so
	// a tail parse keeps the title an earlier pass derived.
	if next.Title == "" {
		next.Title = firstUserTitle(recs)
	}
	for i := range recs {
		recs[i].Title = next.Title
	}
	return recs, next, err
}
