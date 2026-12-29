package adapter

import (
	"path/filepath"
	"strings"
)

// Info is the listing metadata for one session, extracted in a single parse.
type Info struct {
	SessionID string
	Project   string
	Title     string
	FirstTs   int64
	LastTs    int64 // from record timestamps; callers usually prefer file mtime
	MsgCount  int
	Mode      string
}

// ReadInfo parses a session file once and returns its listing metadata. The
// session_meta refresh only calls this for new/changed files, so the full-parse
// cost is paid only when a file actually changes.
func ReadInfo(sf SessionFile) (Info, error) {
	if sf.agy != nil {
		info := sf.agy.info
		if strings.TrimSpace(info.Title) == "" && sf.agy.text != agyNoText {
			recs, err := sf.agy.records()
			if err != nil {
				return Info{}, err
			}
			if len(recs) > 0 {
				info.Title = recs[0].Title
			}
		}
		return info, nil
	}
	recs, cur, err := ParseFrom(sf, Cursor{})
	if err != nil {
		return Info{}, err
	}
	if sf.Source == SourceMemory {
		info := Info{Mode: Mode(sf.Path, sf.Source), SessionID: cur.SessionID, MsgCount: len(recs)}
		if len(recs) > 0 {
			record := recs[0]
			info.Project, info.Title = record.Project, record.Title
			info.FirstTs, info.LastTs = record.Timestamp, record.Timestamp
		}
		return info, nil
	}
	info := Info{Mode: Mode(sf.Path, sf.Source), MsgCount: len(recs), Title: cur.Title,
		SessionID: cur.SessionID, Project: cur.Project, FirstTs: cur.Ts}
	if len(recs) > 0 {
		info.SessionID = recs[0].SessionID
		info.Project = recs[0].Project
		var first, last int64
		for _, r := range recs {
			if r.Timestamp <= 0 {
				continue
			}
			if first == 0 || r.Timestamp < first {
				first = r.Timestamp
			}
			if r.Timestamp > last {
				last = r.Timestamp
			}
		}
		info.FirstTs, info.LastTs = first, last
	}
	if info.SessionID == "" {
		info.SessionID = sessionIDFromPath(sf)
	}
	if strings.TrimSpace(info.Title) == "" {
		info.Title = cur.PromptTitle
	}
	return info, nil
}

// sessionIDFromPath recovers a session id from the filename when a transcript
// has no parseable message records yet (brand-new session).
func sessionIDFromPath(sf SessionFile) string {
	base := strings.TrimSuffix(filepath.Base(plainJSONLPath(sf.Path, sf.Source)), ".jsonl")
	if sf.Source == SourceCodex {
		// rollout-<timestamp>-<uuid>: the uuid is the trailing 5 hyphen groups.
		if parts := strings.Split(base, "-"); len(parts) >= 5 {
			return strings.Join(parts[len(parts)-5:], "-")
		}
	}
	return base
}
