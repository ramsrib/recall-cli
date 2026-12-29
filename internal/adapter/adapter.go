// Package adapter discovers Claude Code, Codex and Antigravity sessions and
// normalizes their messages into a single Record shape.
package adapter

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/klauspost/compress/zstd"
)

// Supported transcript and memory sources.
const (
	SourceClaude = "claude"
	SourceCodex  = "codex"
	SourceAgy    = "agy"
	SourceMemory = "memory"
	// Agy and Memory are aliases kept for existing callers.
	Agy    = SourceAgy
	Memory = SourceMemory
)

// ValidSource reports whether s is a supported session transcript source name.
func ValidSource(s string) bool {
	return s == SourceClaude || s == SourceCodex || s == SourceAgy
}

// ValidSearchSource reports whether s is a supported search source name.
func ValidSearchSource(s string) bool {
	return ValidSource(s) || s == SourceMemory
}

// Record is one normalized message or memory note.
type Record struct {
	Source    string // "claude" | "codex" | "agy" | "memory"
	SessionID string
	Project   string // working directory the session ran in
	Title     string // session title (whole-session)
	Timestamp int64  // unix seconds
	Role      string // "user" | "assistant" | "memory"
	Text      string
}

// SessionFile identifies one transcript or memory note. For agy, Path is a database locator.
type SessionFile struct {
	Path   string
	Source string
	agy    *agySession
}

// SupportsAppend reports whether sf is an append-only transcript that can be
// resumed from a byte cursor.
func (sf SessionFile) SupportsAppend() bool {
	return sf.Source != SourceAgy && sf.Source != SourceMemory
}

// Mode returns the session's mode ("interactive"|"exec"), using the in-memory
// Antigravity snapshot metadata when available.
func (sf SessionFile) Mode() string {
	if sf.agy != nil && sf.agy.info.Mode != "" {
		return sf.agy.info.Mode
	}
	return Mode(sf.Path, sf.Source)
}

// OpenSession opens a single session by path and source. The caller must invoke
// the returned cleanup function when finished reading the session.
func OpenSession(path, source string) (SessionFile, func(), error) {
	if source == SourceAgy {
		return OpenAgySession(path)
	}
	return SessionFile{Path: path, Source: source}, func() {}, nil
}

// TranscriptChecker checks paths for one command. For Antigravity it reads
// the conversation IDs from one snapshot per database encountered.
func TranscriptChecker() func(path, source string) bool {
	check := TranscriptStateChecker()
	return func(path, source string) bool {
		exists, _ := check(path, source)
		return exists
	}
}

// TranscriptStateChecker checks transcript existence for one command and, for
// Antigravity, also returns each conversation's mode ("interactive"|"exec")
// from the same single snapshot per database encountered.
func TranscriptStateChecker() func(path, source string) (exists bool, mode string) {
	agyModes := map[string]map[string]string{}
	return func(path, source string) (bool, string) {
		if source == SourceAgy {
			dbPath, id, ok := agyLocator(path)
			if !ok {
				return false, ""
			}
			modes, read := agyModes[dbPath]
			if !read {
				var err error
				modes, err = agyConversationModes(dbPath)
				if errors.Is(err, os.ErrNotExist) {
					modes = map[string]string{}
				}
				agyModes[dbPath] = modes
			}
			if modes == nil {
				return true, "" // keep hits when the snapshot couldn't be read
			}
			mode, exists := modes[id]
			return exists, mode
		}
		info, err := os.Stat(path)
		if err != nil {
			return !errors.Is(err, os.ErrNotExist), ""
		}
		return !info.IsDir(), ""
	}
}

// Stamp returns the session's freshness key and a time for its last activity.
// For an Antigravity session, size is how many extra databases have a copy.
// For a file, the time is the modification time, which a copy or restore resets, so
// prefer Info.LastTs, the last event recorded inside.
func (sf SessionFile) Stamp() (mtimeNs, size, lastTs int64, err error) {
	if sf.agy != nil {
		return sf.agy.revision, int64(len(sf.agy.copies) - 1), sf.agy.info.LastTs, nil
	}
	fi, err := os.Stat(sf.Path)
	if err != nil {
		return 0, 0, 0, err
	}
	return fi.ModTime().UnixNano(), fi.Size(), fi.ModTime().Unix(), nil
}

// Unread returns an error if a database that could hold another copy of an
// Antigravity session can't be read, so that sf may be incomplete.
func (sf SessionFile) Unread() error {
	if sf.agy == nil {
		return nil
	}
	return sf.agy.unread
}

// Discovery holds discovered sessions plus any sources whose scan failed with
// an error other than a missing root directory. Callers must not prune indexed
// entries for incomplete sources.
type Discovery struct {
	Files      []SessionFile
	Incomplete map[string]error
	unreadAgy  map[string]error // by database
	closeFn    func()
}

// Outdated reports whether an indexed session was read from an Antigravity
// database that can't be read now. path and size are the ones it was indexed
// with. It must stay as it is, whichever locator the conversation has now:
// reading it again would lose what only that database had.
func (d Discovery) Outdated(path, source string, size int64) bool {
	if source != SourceAgy || len(d.unreadAgy) == 0 {
		return false
	}
	database, _, ok := agyLocator(path)
	return ok && (size > 0 || d.unreadAgy[database] != nil)
}

// Close releases any temporary snapshots opened during discovery.
func (d Discovery) Close() {
	if d.closeFn != nil {
		d.closeFn()
	}
}

// Discover finds all sessions. The caller must call Close on the returned
// Discovery after finishing with its files.
func Discover() (Discovery, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return Discovery{}, err
	}
	var out []SessionFile
	incomplete := map[string]error{}
	for _, source := range []string{SourceClaude, SourceCodex} {
		for _, root := range jsonlRoots(home, source) {
			if _, err := os.Stat(root); err != nil {
				if !errors.Is(err, os.ErrNotExist) && incomplete[source] == nil {
					incomplete[source] = err
				}
				continue
			}
			_ = walkRoot(root, func(path string, d fs.DirEntry, err error) error {
				if err != nil {
					if !errors.Is(err, os.ErrNotExist) && incomplete[source] == nil {
						incomplete[source] = err
					}
					return nil
				}
				if d.IsDir() && excludedJSONLDir(d.Name(), source) {
					return fs.SkipDir
				}
				if !d.IsDir() && jsonlNameMatches(d.Name(), source) && !hasPlainRollout(path, source) {
					out = append(out, SessionFile{Path: path, Source: source})
				}
				return nil
			})
		}
	}
	agy := scanAgy(filepath.Join(home, ".gemini"), "")
	if err := agy.err(); err != nil {
		incomplete[SourceAgy] = err
	}
	mem, memErr := discoverMemory(home)
	if memErr != nil {
		incomplete[SourceMemory] = memErr
	}
	out = append(out, agy.files...)
	out = append(out, mem...)
	return Discovery{
		Files:      out,
		Incomplete: incomplete,
		unreadAgy:  agy.unread,
		closeFn:    agy.close,
	}, nil
}

// walkRoot is filepath.WalkDir for a source's root directory, which may itself
// be a symlink. WalkDir doesn't follow one unless the path ends in a separator.
// Paths passed to fn stay under root, so they keep matching the index.
func walkRoot(root string, fn fs.WalkDirFunc) error {
	return filepath.WalkDir(root+string(filepath.Separator), fn)
}

func jsonlRoots(home, source string) []string {
	switch source {
	case SourceClaude:
		return []string{filepath.Join(home, ".claude", "projects")}
	case SourceCodex:
		return []string{filepath.Join(home, ".codex", "sessions"), filepath.Join(home, ".codex", "archived_sessions")}
	default:
		return nil
	}
}

func jsonlNameMatches(name, source string) bool {
	name = plainJSONLPath(name, source)
	if !strings.HasSuffix(name, ".jsonl") || strings.HasSuffix(name, ".mentes.jsonl") {
		return false
	}
	if source == SourceClaude {
		return true
	}
	return strings.HasPrefix(name, "rollout-")
}

// RolloutBase returns the logical rollout path, stripping the .zst suffix for
// compressed Codex rollouts so plain and compressed forms of the same file can
// be matched during replacement and vector reuse.
func RolloutBase(path, source string) string {
	if _, id, ok := agyLocator(path); ok && source == SourceAgy {
		return "agy#" + id
	}
	return plainJSONLPath(path, source)
}

func plainJSONLPath(path, source string) string {
	if source == SourceCodex && strings.HasSuffix(path, ".jsonl.zst") {
		return strings.TrimSuffix(path, ".zst")
	}
	return path
}

// Prefer the plain rollout while Codex is replacing it with a compressed copy.
func hasPlainRollout(path, source string) bool {
	plain := plainJSONLPath(path, source)
	if plain == path {
		return false
	}
	info, err := os.Stat(plain)
	return err == nil && !info.IsDir()
}

func excludedJSONLDir(name, source string) bool {
	// Claude sub-agents share the parent session's ID.
	return source == SourceClaude && name == "subagents"
}

// EligibleJSONLPath rechecks the discovery rules for a registry entry missing
// from a scan. The caller separately checks whether the transcript is still present.
func EligibleJSONLPath(path, source string) bool {
	home, err := os.UserHomeDir()
	if err != nil || !jsonlNameMatches(filepath.Base(path), source) {
		return false
	}
	path = filepath.Clean(path)
	if hasPlainRollout(path, source) {
		return false
	}
	for _, root := range jsonlRoots(home, source) {
		rel, err := filepath.Rel(root, path)
		if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			continue
		}
		for parent := filepath.Dir(rel); parent != "."; parent = filepath.Dir(parent) {
			if excludedJSONLDir(filepath.Base(parent), source) {
				return false
			}
		}
		// Discovery follows a symlink at the root but not below it.
		for dir := filepath.Dir(path); ; dir = filepath.Dir(dir) {
			stat := os.Lstat
			if dir == root {
				stat = os.Stat
			}
			info, err := stat(dir)
			if err != nil {
				return !errors.Is(err, os.ErrNotExist)
			}
			if !info.IsDir() {
				return false
			}
			if dir == root {
				return true
			}
		}
	}
	return false
}

// openTranscript streams the logical JSONL bytes and closes both the decoder
// and the underlying file when the caller is done.
func openTranscript(path, source string) (io.Reader, func(), error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	closeFile := func() { _ = f.Close() }
	if plainJSONLPath(path, source) == path {
		return f, closeFile, nil
	}
	// A valid zstd frame always begins with a 4-byte magic number; treat an
	// empty .zst file as truncated rather than a valid empty transcript.
	if fi, err := f.Stat(); err == nil && fi.Size() == 0 {
		closeFile()
		return nil, nil, fmt.Errorf("empty zstd transcript %s: %w", path, io.ErrUnexpectedEOF)
	}
	decoder, err := zstd.NewReader(f, zstd.WithDecoderConcurrency(1))
	if err != nil {
		closeFile()
		return nil, nil, err
	}
	return decoder, func() {
		decoder.Close()
		closeFile()
	}, nil
}

// Parse reads a whole session file.
func Parse(sf SessionFile) ([]Record, error) {
	recs, _, err := ParseFrom(sf, Cursor{})
	return recs, err
}

// Cursor marks where a previous parse of a file stopped, so the next pass can
// read only what was appended since. Transcripts are append-only logs, and a
// live session grows by a few messages between passes while its file can be
// tens of MB; re-reading (and re-embedding) the whole thing each time is the
// cost this avoids.
type Cursor struct {
	Offset int64 `json:"offset"` // JSONL bytes consumed (after decompression), through a complete line
	// PrefixHash is a SHA-256 of JSONL bytes [0, Offset). If the transcript no longer
	// starts with them, it was rewritten rather than appended to.
	PrefixHash string `json:"prefix_hash"`

	// Session context a tail parse cannot see. Codex states the session id,
	// cwd and start time once, in the session_meta line at the top; the title
	// comes from an ai-title line (Claude) or the first real user message (Codex).
	SessionID   string `json:"session_id,omitempty"`
	Project     string `json:"project,omitempty"`
	Ts          int64  `json:"ts,omitempty"`
	Title       string `json:"title,omitempty"`
	CustomTitle bool   `json:"custom_title,omitempty"`
	PromptTitle string `json:"prompt_title,omitempty"`

	// LastTs is the latest event among the lines this parse read, searchable or
	// not. It isn't saved, so a resumed parse covers only the tail.
	LastTs int64 `json:"-"`
}

// ErrRewritten means a file no longer starts with what its cursor consumed, so
// it has to be parsed from the start.
var ErrRewritten = errors.New("transcript was rewritten, not appended to")

// ParseFrom parses the records appended after cur (from the start for a zero
// Cursor) and returns the cursor for the next pass. Every returned record
// carries next.Title, which may differ from cur.Title when the tail renamed
// the session. It returns ErrRewritten if the file no longer begins with the
// bytes cur consumed. Checking that costs one sequential read of the prefix,
// far less than parsing it.
func ParseFrom(sf SessionFile, cur Cursor) (recs []Record, next Cursor, err error) {
	if sf.Source == SourceMemory {
		if cur != (Cursor{}) {
			return nil, cur, ErrRewritten
		}
		recs, err := parseMemory(sf.Path)
		if err != nil {
			return nil, cur, err
		}
		if len(recs) > 0 {
			return recs, Cursor{SessionID: recs[0].SessionID}, nil
		}
		// Keep a non-zero cursor even for an empty note so the indexer
		// replaces the entire file on its next change.
		id, _ := memoryLocation(sf.Path)
		return recs, Cursor{SessionID: id}, nil
	}
	if sf.agy != nil {
		recs, err := sf.agy.records()
		return recs, Cursor{}, err
	}
	r, closeTranscript, err := openTranscript(sf.Path, sf.Source)
	if err != nil {
		return nil, cur, err
	}
	defer closeTranscript()
	h := sha256.New()
	if cur.Offset > 0 {
		if _, err := io.CopyN(h, r, cur.Offset); err != nil || hex.EncodeToString(h.Sum(nil)) != cur.PrefixHash {
			return nil, cur, ErrRewritten
		}
	}
	ls := &lines{r: bufio.NewReaderSize(r, 1<<20), h: h, end: cur.Offset}
	switch sf.Source {
	case SourceClaude:
		recs, next, err = parseClaude(ls, cur)
	case SourceCodex:
		recs, next, err = parseCodex(ls, cur)
	default:
		return nil, cur, fmt.Errorf("unknown source %q", sf.Source)
	}
	if err != nil {
		return nil, cur, err
	}
	if cur.Offset == 0 && ls.end == 0 && plainJSONLPath(sf.Path, sf.Source) != sf.Path {
		return nil, cur, fmt.Errorf("empty zstd transcript %s: %w", sf.Path, io.ErrUnexpectedEOF)
	}
	next.Offset, next.PrefixHash = ls.end, hex.EncodeToString(h.Sum(nil))
	return recs, next, nil
}

// lines reads a transcript onward from a cursor's offset, adding every byte it
// consumes to the prefix hash.
type lines struct {
	r   *bufio.Reader
	h   hash.Hash
	end int64 // offset just past the last consumed line
}

// each calls fn with every complete line left in the file.
func (l *lines) each(fn func(line []byte)) error {
	for {
		line, err := l.r.ReadBytes('\n')
		if err != nil && err != io.EOF {
			return err
		}
		if len(line) > 0 {
			// An unterminated last line may be a record still being written.
			// Take it only once it parses; otherwise leave it for the next pass.
			if line[len(line)-1] != '\n' && !json.Valid(line) {
				return nil
			}
			l.h.Write(line)
			l.end += int64(len(line))
			fn(bytes.TrimRight(line, "\r\n"))
		}
		if err == io.EOF {
			return nil
		}
	}
}

// parseISO parses an RFC3339(/Nano) timestamp to unix seconds; 0 on failure.
func parseISO(s string) int64 {
	if s == "" {
		return 0
	}
	if t, err := time.Parse(time.RFC3339Nano, s); err == nil {
		return t.Unix()
	}
	if t, err := time.Parse(time.RFC3339, s); err == nil {
		return t.Unix()
	}
	return 0
}
