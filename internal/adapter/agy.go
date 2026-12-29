package adapter

import (
	"bufio"
	"cmp"
	"crypto/sha256"
	"database/sql"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	_ "modernc.org/sqlite"
)

const agyDatabase = "conversation_summaries.db"

// agyNames are the directories under ~/.gemini that can hold a database. A
// conversation can be in both, because the desktop app mirrors CLI ones.
var agyNames = []string{"antigravity-cli", "antigravity"}

// agySession is one conversation, merged from every database that has it. A copy
// can lack the replies, the prompts or the newest activity, so none of them is
// enough alone.
type agySession struct {
	info     Info
	revision int64
	copies   []agyCopy // the first one gives the session its locator
}

// agyCopy is what one database knows about a conversation.
type agyCopy struct {
	path     string // of the database
	db       *sql.DB
	info     Info
	revision int64
	lastNs   int64
	hasText  bool
	history  []agyPrompt
}

type agyPrompt struct {
	Display        string `json:"display"`
	Timestamp      int64  `json:"timestamp"` // Unix milliseconds
	Workspace      string `json:"workspace"`
	ConversationID string `json:"conversationId"`
	Type           string `json:"type"`
}

// discoverAgy returns the sessions of every readable database. The error names
// the ones that could not be read, and the cleanup function is never nil.
func discoverAgy(home string) ([]SessionFile, func(), error) {
	return readAgy(filepath.Join(home, ".gemini"), "")
}

// readAgy merges the databases under root. An empty id reads all conversations.
func readAgy(root, id string) ([]SessionFile, func(), error) {
	var files []SessionFile
	var errs []error
	var cleanups []func()
	byID := make(map[string]int)
	for _, name := range agyNames {
		path := filepath.Join(root, name, agyDatabase)
		if _, err := os.Stat(path); err != nil {
			if !errors.Is(err, os.ErrNotExist) {
				errs = append(errs, fmt.Errorf("stat Antigravity database at %s: %w", path, err))
			}
			continue
		}
		copies, closeSnapshot, err := readAgyDatabase(path, id)
		if err != nil {
			errs = append(errs, fmt.Errorf("read Antigravity sessions at %s: %w", path, err))
			continue
		}
		cleanups = append(cleanups, closeSnapshot)
		for _, c := range copies {
			i, ok := byID[c.info.SessionID]
			if !ok {
				i = len(files)
				byID[c.info.SessionID] = i
				files = append(files, SessionFile{
					Path: path + "#" + c.info.SessionID, Source: Agy, agy: &agySession{},
				})
			}
			files[i].agy.copies = append(files[i].agy.copies, c)
		}
	}
	for _, sf := range files {
		sf.agy.merge()
	}
	return files, func() {
		for _, closeSnapshot := range cleanups {
			closeSnapshot()
		}
	}, errors.Join(errs...)
}

// merge derives the session's metadata from its copies: the newest known title
// and workspace, and the widest range of activity.
func (s *agySession) merge() {
	s.info, s.revision = s.copies[0].info, s.copies[0].revision
	if len(s.copies) == 1 {
		return
	}
	newest := slices.Clone(s.copies)
	slices.SortStableFunc(newest, func(a, b agyCopy) int { return cmp.Compare(b.lastNs, a.lastNs) })
	s.info.Title, s.info.Project = "", ""
	h := sha256.New()
	for i, c := range newest {
		if strings.TrimSpace(s.info.Title) == "" {
			s.info.Title = c.info.Title
		}
		if s.info.Project == "" {
			s.info.Project = c.info.Project
		}
		if c.info.FirstTs > 0 && (s.info.FirstTs == 0 || c.info.FirstTs < s.info.FirstTs) {
			s.info.FirstTs = c.info.FirstTs
		}
		s.info.LastTs = max(s.info.LastTs, c.info.LastTs)
		s.info.MsgCount = max(s.info.MsgCount, c.info.MsgCount)
		if c.info.Mode == "exec" { // an older schema can't tell
			s.info.Mode = "exec"
		}
		_ = binary.Write(h, binary.LittleEndian, s.copies[i].revision)
	}
	s.revision = agyRevision(h.Sum(nil))
}

func agyRevision(sum []byte) int64 { return int64(binary.LittleEndian.Uint64(sum)>>1) | 1 }

func (s *agySession) hasText() bool {
	return slices.ContainsFunc(s.copies, func(c agyCopy) bool { return c.hasText })
}

// DiscoverAgyPaths returns the current Antigravity locators, one per conversation. It
// fails if any database can't be read, because callers prune by the result.
func DiscoverAgyPaths() (map[string]bool, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return nil, err
	}
	files, closeSnapshots, err := discoverAgy(home)
	defer closeSnapshots()
	if err != nil {
		return nil, err
	}
	paths := make(map[string]bool, len(files))
	for _, sf := range files {
		paths[sf.Path] = true
	}
	return paths, nil
}

// OpenAgySession reopens a locator from the sessions registry. Its stamp and
// records come from the same snapshot so summaries can cache the text they read.
func OpenAgySession(locator string) (SessionFile, func(), error) {
	path, id, ok := agyLocator(locator)
	if !ok {
		return SessionFile{}, nil, fmt.Errorf("invalid Antigravity session locator %q", locator)
	}
	files, closeSnapshots, err := readAgy(filepath.Dir(filepath.Dir(path)), id)
	for _, sf := range files {
		if sf.agy.has(path) {
			sf.Path = locator
			return sf, closeSnapshots, nil // another database's error doesn't matter
		}
	}
	closeSnapshots()
	if err != nil {
		return SessionFile{}, nil, err
	}
	return SessionFile{}, nil, fmt.Errorf("Antigravity conversation %q no longer exists", id)
}

func (s *agySession) has(database string) bool {
	return slices.ContainsFunc(s.copies, func(c agyCopy) bool { return c.path == database })
}

func agyLocator(locator string) (path, id string, ok bool) {
	i := strings.LastIndexByte(locator, '#')
	if i < 0 || i == len(locator)-1 || filepath.Base(locator[:i]) != agyDatabase {
		return "", "", false
	}
	return locator[:i], locator[i+1:], true
}

func agyConversationModes(path string) (map[string]string, error) {
	db, cleanup, err := snapshotAgy(path)
	if err != nil {
		return nil, err
	}
	defer cleanup()
	subagentExpr := agySubagentExpr(db)
	rows, err := db.Query(`SELECT s.conversation_id, ` + subagentExpr + ` FROM conversation_summaries AS s`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	modes := map[string]string{}
	for rows.Next() {
		var id string
		var subagent int
		if err := rows.Scan(&id, &subagent); err != nil {
			return nil, err
		}
		if subagent != 0 {
			modes[id] = "exec"
		} else {
			modes[id] = "interactive"
		}
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return modes, nil
}

func readAgyDatabase(path, id string) ([]agyCopy, func(), error) {
	db, closeSnapshot, err := snapshotAgy(path)
	if err != nil {
		return nil, nil, err
	}
	copies, err := agyCopies(db, path, id)
	if err != nil {
		closeSnapshot()
		return nil, nil, err
	}
	return copies, closeSnapshot, nil
}

func agyCopies(db *sql.DB, path, id string) ([]agyCopy, error) {
	history, err := readAgyHistory(filepath.Join(filepath.Dir(path), "history.jsonl"), id)
	if err != nil {
		return nil, err
	}
	subagentExpr := agySubagentExpr(db)
	// Antigravity writes a metadata row (chunk_index = -1) separately from
	// the text chunks. Track both so a summary update and a later FTS update
	// each invalidate just this conversation's index entry.
	rows, err := db.Query(`
		WITH fts AS (
			SELECT conversation_id,
				MAX(CAST(last_modified_time AS INTEGER)) AS modified,
				MAX(CAST(last_step_created_at AS INTEGER)) AS last_step,
				SUM(CASE WHEN user_body <> '' OR agent_body <> '' THEN 1 ELSE 0 END) AS bodies
			FROM conversations_fts
			WHERE (?1 = '' OR conversation_id = ?1)
			GROUP BY conversation_id
		)
		SELECT s.conversation_id, s.title, s.workspace_uris, s.step_count,
			CAST(s.last_modified_time AS TEXT), CAST(s.last_user_input_time AS TEXT),
			COALESCE(fts.modified, 0), COALESCE(fts.last_step, 0), COALESCE(fts.bodies, 0),
			`+subagentExpr+`
		FROM conversation_summaries AS s
		LEFT JOIN fts ON fts.conversation_id = s.conversation_id
		WHERE s.conversation_id <> '' AND (?1 = '' OR s.conversation_id = ?1)
		ORDER BY s.conversation_id`, id)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var copies []agyCopy
	for rows.Next() {
		var info Info
		var uris, modified, lastUser string
		var ftsModified, ftsLastStep, bodies int64
		var subagent int
		if err := rows.Scan(&info.SessionID, &info.Title, &uris, &info.MsgCount, &modified,
			&lastUser, &ftsModified, &ftsLastStep, &bodies, &subagent); err != nil {
			return nil, err
		}
		info.Mode = "interactive"
		if subagent != 0 {
			info.Mode = "exec"
		}
		info.Project = agyWorkspace(uris)
		lastNs := max(agyTime(modified), agyTime(lastUser), ftsModified, ftsLastStep)
		prompts := history[info.SessionID]
		var firstPrompt, lastPrompt int64
		for _, p := range prompts {
			if p.Timestamp > 0 && (firstPrompt == 0 || p.Timestamp < firstPrompt) {
				firstPrompt = p.Timestamp
			}
			lastPrompt = max(lastPrompt, p.Timestamp)
			if info.Project == "" && filepath.IsAbs(p.Workspace) {
				info.Project = p.Workspace
			}
		}
		if lastPrompt > 0 {
			lastNs = max(lastNs, time.UnixMilli(lastPrompt).UnixNano())
		}
		info.LastTs = lastNs / int64(time.Second)
		info.FirstTs = firstPrompt / 1000
		if info.FirstTs == 0 {
			info.FirstTs = agyTime(lastUser) / int64(time.Second)
		}
		if info.FirstTs == 0 {
			info.FirstTs = info.LastTs
		}
		// A per-conversation revision also invalidates cached summaries. The
		// shared database mtime would invalidate every conversation at once.
		h := sha256.New()
		err := json.NewEncoder(h).Encode([]any{
			info, modified, lastUser, ftsModified, ftsLastStep, bodies, prompts,
		})
		if err != nil {
			return nil, err
		}
		copies = append(copies, agyCopy{
			path: path, db: db, info: info, revision: agyRevision(h.Sum(nil)), lastNs: lastNs,
			hasText: bodies > 0 || len(prompts) > 0, history: prompts,
		})
	}
	return copies, rows.Err()
}

// agySubagentExpr builds a SQL expression reporting whether a summary row is
// a subagent conversation, tolerating older Antigravity DB schemas that lack
// parent_conversation_id or nesting_depth.
func agySubagentExpr(db *sql.DB) string {
	rows, err := db.Query(`SELECT name FROM pragma_table_info('conversation_summaries')`)
	if err != nil {
		return "0"
	}
	defer rows.Close()
	var conds []string
	for rows.Next() {
		var name string
		if rows.Scan(&name) != nil {
			continue
		}
		switch name {
		case "parent_conversation_id":
			conds = append(conds, "COALESCE(s.parent_conversation_id, '') <> ''")
		case "nesting_depth":
			conds = append(conds, "COALESCE(s.nesting_depth, 0) > 0")
		}
	}
	if len(conds) == 0 {
		return "0"
	}
	return "CASE WHEN " + strings.Join(conds, " OR ") + " THEN 1 ELSE 0 END"
}

// records merges the text of all copies.
func (s *agySession) records() ([]Record, error) {
	var records []Record
	for i, c := range s.copies {
		more, err := c.records()
		if err != nil {
			return nil, err
		}
		if i == 0 {
			records = more
		} else {
			records = mergeAgyRecords(records, more)
		}
	}
	title := s.info.Title
	if strings.TrimSpace(title) == "" {
		title = firstUserTitle(records)
	}
	for i := range records {
		records[i].Title, records[i].Project = title, s.info.Project
	}
	return records, nil
}

// mergeAgyRecords adds the records of another copy that aren't in records yet,
// each after the one it follows there. The copies share no message IDs, and one
// can hold in a single text what the other has in several, so a record counts as
// present if its words are part of a text with the same role.
func mergeAgyRecords(records, more []Record) []Record {
	words := func(r Record) string { return " " + strings.Join(strings.Fields(r.Text), " ") + " " }
	have := make([]string, len(records))
	for i, r := range records {
		have[i] = words(r)
	}
	at := 0 // where the next missing record goes
	for _, r := range more {
		text := words(r)
		find := func(from int, match func(have, text string) bool) int {
			for i := from; i < len(records); i++ {
				if records[i].Role == r.Role && match(have[i], text) {
					return i
				}
			}
			return -1
		}
		equal := func(a, b string) bool { return a == b }
		i := find(at, equal)
		if i < 0 {
			i = find(0, equal)
		}
		if i < 0 {
			i = find(0, strings.Contains)
		}
		if i < 0 {
			// A prompt must not come between another one and its replies.
			for r.Role == "user" && at < len(records) && records[at].Role != "user" {
				at++
			}
			records, have = slices.Insert(records, at, r), slices.Insert(have, at, text)
			i = at
		}
		at = max(at, i+1)
	}
	return records
}

func (s *agyCopy) records() ([]Record, error) {
	rows, err := s.db.Query(`
		SELECT COALESCE(user_body, ''), COALESCE(agent_body, '')
		FROM conversations_fts WHERE conversation_id = ?
		ORDER BY CAST(chunk_index AS INTEGER), rowid`, s.info.SessionID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var records []Record
	add := func(role, text string, ts int64) {
		if strings.TrimSpace(text) != "" {
			records = append(records, Record{
				Source: Agy, SessionID: s.info.SessionID, Timestamp: ts, Role: role, Text: text,
			})
		}
	}
	hasUser := false
	for rows.Next() {
		var user, agent string
		if err := rows.Scan(&user, &agent); err != nil {
			return nil, err
		}
		hasUser = hasUser || strings.TrimSpace(user) != ""
		add("user", user, s.info.LastTs)
		add("assistant", agent, s.info.LastTs)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if !hasUser && len(s.history) > 0 {
		agentRecords := records
		records = nil
		for _, p := range s.history {
			ts := p.Timestamp / 1000
			if ts == 0 {
				ts = s.info.LastTs
			}
			add("user", p.Display, ts)
		}
		records = append(records, agentRecords...)
	}
	return records, nil
}

func readAgyHistory(path, id string) (map[string][]agyPrompt, error) {
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	history := make(map[string][]agyPrompt)
	lines := &lines{r: bufio.NewReader(f), h: sha256.New()}
	err = lines.each(func(line []byte) {
		var p agyPrompt
		if json.Unmarshal(line, &p) == nil && p.ConversationID != "" &&
			(id == "" || p.ConversationID == id) && p.Type != "slash_command" &&
			strings.TrimSpace(p.Display) != "" {
			history[p.ConversationID] = append(history[p.ConversationID], p)
		}
	})
	return history, err
}

func agyWorkspace(raw string) string {
	var uris []string
	if json.Unmarshal([]byte(raw), &uris) != nil {
		return ""
	}
	for _, uri := range uris {
		u, err := url.Parse(uri)
		if err == nil && u.Scheme == "file" && (u.Host == "" || u.Host == "localhost") &&
			filepath.IsAbs(u.Path) {
			return u.Path
		}
	}
	return ""
}

// SQLite stores summary timestamps as datetime text and FTS timestamps as Unix
// nanoseconds. Treat the zero dates used for empty sessions as unknown.
func agyTime(raw string) int64 {
	for _, layout := range []string{time.RFC3339Nano, "2006-01-02 15:04:05.999999999Z07:00", time.DateTime} {
		if t, err := time.Parse(layout, raw); err == nil && t.After(time.Unix(0, 0)) {
			return t.UnixNano()
		}
	}
	return 0
}

// snapshots tracks the live snapshot directories, so a command that is killed
// by a signal can remove its copies of the user's conversations.
var snapshots = struct {
	sync.Mutex
	dirs map[string]bool
}{dirs: map[string]bool{}}

func newSnapshotDir() (string, error) {
	snapshots.Lock()
	defer snapshots.Unlock()
	dir, err := os.MkdirTemp("", "recall-agy-")
	if err == nil {
		snapshots.dirs[dir] = true
	}
	return dir, err
}

func removeSnapshotDir(dir string) {
	snapshots.Lock()
	defer snapshots.Unlock()
	_ = os.RemoveAll(dir)
	delete(snapshots.dirs, dir)
}

// RemoveSnapshots deletes every live snapshot. Call it only right before the
// process exits: it keeps the lock so that no new snapshot can start.
func RemoveSnapshots() {
	snapshots.Lock()
	for dir := range snapshots.dirs {
		// A copy still in progress can add a file during the removal.
		for range 5 {
			if os.RemoveAll(dir) == nil {
				break
			}
		}
	}
}

func snapshotAgy(path string) (*sql.DB, func(), error) {
	dir, err := newSnapshotDir()
	if err != nil {
		return nil, nil, err
	}
	copyPath := filepath.Join(dir, agyDatabase)
	suffixes := []string{"", "-wal", "-shm"}
	// A checkpoint, file replacement, or WAL append during a copy can mix
	// generations. Retry if any of the source files changed while copying.
	for range 3 {
		before, err := agyFileStats(path, suffixes)
		if err != nil {
			removeSnapshotDir(dir)
			return nil, nil, err
		}
		var copyErr error
		for i, suffix := range suffixes {
			if before[i] != nil {
				copyErr = copyAgyFile(path+suffix, copyPath+suffix)
			} else if err := os.Remove(copyPath + suffix); err != nil && !errors.Is(err, os.ErrNotExist) {
				copyErr = err
			}
			if copyErr != nil {
				break
			}
		}
		after, err := agyFileStats(path, suffixes)
		if err == nil && !agyFilesUnchanged(before, after) {
			continue
		}
		if err := errors.Join(copyErr, err); err != nil {
			removeSnapshotDir(dir)
			return nil, nil, err
		}
		dsn := url.URL{Scheme: "file", Path: copyPath, RawQuery: "mode=rw"}
		db, err := sql.Open("sqlite", dsn.String())
		if err != nil {
			removeSnapshotDir(dir)
			return nil, nil, err
		}
		db.SetMaxOpenConns(1)
		return db, func() {
			db.Close()
			removeSnapshotDir(dir)
		}, nil
	}
	removeSnapshotDir(dir)
	return nil, nil, fmt.Errorf("Antigravity database changed while taking a snapshot: %s", path)
}

func agyFileStats(path string, suffixes []string) ([]os.FileInfo, error) {
	stats := make([]os.FileInfo, len(suffixes))
	for i, suffix := range suffixes {
		fi, err := os.Stat(path + suffix)
		if i > 0 && errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		stats[i] = fi
	}
	return stats, nil
}

func agyFilesUnchanged(before, after []os.FileInfo) bool {
	for i, first := range before {
		last := after[i]
		if first == nil && last == nil {
			continue
		}
		if first == nil || last == nil || !os.SameFile(first, last) ||
			first.Size() != last.Size() || !first.ModTime().Equal(last.ModTime()) {
			return false
		}
	}
	return true
}

func copyAgyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	_, err = io.Copy(out, in)
	return errors.Join(err, out.Close())
}
