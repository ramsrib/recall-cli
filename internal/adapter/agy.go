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
	"maps"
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

// AgyParseVersion identifies the rules that turn the databases into records.
// Raise it when they change: it is part of every session's revision, so the
// index and the cached summaries are both made again. A variable only for tests.
var AgyParseVersion = 6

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
	unread   error     // databases that could hold another copy but can't be read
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
	textNs   int64 // when its FTS text was last written, at the latest
	lastUser int64 // when the last prompt was sent, in Unix nanoseconds
}

type agyPrompt struct {
	Display        string `json:"display"`
	Timestamp      int64  `json:"timestamp"` // Unix milliseconds
	Workspace      string `json:"workspace"`
	ConversationID string `json:"conversationId"`
	Type           string `json:"type"`
}

// agyScan is what the databases hold right now.
type agyScan struct {
	files  []SessionFile
	unread map[string]error // databases that can't be read
	closes []func()
}

func (s *agyScan) close() {
	for _, closeSnapshot := range s.closes {
		closeSnapshot()
	}
}

func (s *agyScan) err() error {
	var errs []error
	for _, path := range slices.Sorted(maps.Keys(s.unread)) {
		errs = append(errs, s.unread[path])
	}
	return errors.Join(errs...)
}

// scanAgy merges the databases under root, ~/.gemini. An empty id reads all
// conversations. The caller must close the result.
func scanAgy(root, id string) *agyScan {
	scan := &agyScan{unread: map[string]error{}}
	byID := make(map[string]int)
	for _, name := range agyNames {
		path := filepath.Join(root, name, agyDatabase)
		if _, err := os.Stat(path); err != nil {
			if !errors.Is(err, os.ErrNotExist) {
				scan.unread[path] = fmt.Errorf("stat Antigravity database at %s: %w", path, err)
			}
			continue
		}
		copies, closeSnapshot, err := readAgyDatabase(path, id)
		if err != nil {
			scan.unread[path] = fmt.Errorf("read Antigravity sessions at %s: %w", path, err)
			continue
		}
		scan.closes = append(scan.closes, closeSnapshot)
		for _, c := range copies {
			i, ok := byID[c.info.SessionID]
			if !ok {
				i = len(scan.files)
				byID[c.info.SessionID] = i
				scan.files = append(scan.files, SessionFile{
					Path: path + "#" + c.info.SessionID, Source: Agy, agy: &agySession{},
				})
			}
			scan.files[i].agy.copies = append(scan.files[i].agy.copies, c)
		}
	}
	for _, sf := range scan.files {
		sf.agy.merge()
		sf.agy.unread = scan.err()
	}
	return scan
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
	scan := scanAgy(filepath.Join(home, ".gemini"), "")
	defer scan.close()
	if err := scan.err(); err != nil {
		return nil, err
	}
	paths := make(map[string]bool, len(scan.files))
	for _, sf := range scan.files {
		paths[sf.Path] = true
	}
	return paths, nil
}

// OpenAgySession reopens a locator from the sessions registry. Its stamp and
// records come from the same snapshot so summaries can cache the text they read.
// If another database can't be read, Unread says so.
func OpenAgySession(locator string) (SessionFile, func(), error) {
	path, id, ok := agyLocator(locator)
	if !ok {
		return SessionFile{}, nil, fmt.Errorf("invalid Antigravity session locator %q", locator)
	}
	scan := scanAgy(filepath.Dir(filepath.Dir(path)), id)
	for _, sf := range scan.files {
		if sf.agy.has(path) {
			sf.Path = locator
			return sf, scan.close, nil
		}
	}
	scan.close()
	if err := scan.err(); err != nil {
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
		textNs := max(ftsModified, ftsLastStep)
		if textNs <= 0 {
			textNs = lastNs
		}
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
			AgyParseVersion, info, modified, lastUser, ftsModified, ftsLastStep, bodies, prompts,
		})
		if err != nil {
			return nil, err
		}
		copies = append(copies, agyCopy{
			path: path, db: db, info: info, revision: agyRevision(h.Sum(nil)), lastNs: lastNs,
			hasText: bodies > 0 || len(prompts) > 0, history: prompts,
			textNs: textNs, lastUser: agyTime(lastUser),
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

// agyRecord is a record with what is known about its place in the conversation.
// Times are Unix nanoseconds, or 0 if unknown.
type agyRecord struct {
	Record
	words  string  // the text with single spaces
	lines  string  // the same per line, with a newline around each
	sent   int64   // when the prompt was sent, from history.jsonl
	row    *agyRow // where the text is in FTS, or nil
	guess  int64   // a likely time, good enough to order by
	latest int64   // it was not written after this
	paired bool    // it equals a record of the other list in a merge
}

// agyRow is an FTS row: usually a turn, with a prompt and the replies to it. The
// row grows until the turn ends, and its step is the time of the last one.
type agyRow struct {
	index       int64 // chunk_index
	step        int64
	user, agent string // words
}

func newAgyRecord(role, text string) agyRecord {
	r := agyRecord{Record: Record{Source: Agy, Role: role, Text: text}, lines: "\n"}
	r.words = strings.Join(strings.Fields(text), " ")
	for line := range strings.Lines(text) {
		if line = strings.Join(strings.Fields(line), " "); line != "" {
			r.lines += line + "\n"
		}
	}
	return r
}

// when is the best known time, to order by.
func (r *agyRecord) when() int64 {
	if r.sent == 0 && r.row != nil && r.row.step > 0 {
		return r.row.step
	}
	return cmp.Or(r.sent, r.guess)
}

// grew reports whether a and b can be one row, read before and after it grew.
func (a *agyRow) grew(b *agyRow) bool {
	part := func(x, y string) bool { return strings.HasPrefix(x, y) || strings.HasPrefix(y, x) }
	return a.index == b.index && a.agent+b.agent != "" && part(a.user, b.user) && part(a.agent, b.agent)
}

// agyClockSlack is how far apart history.jsonl and FTS can record one prompt.
const agyClockSlack = int64(5 * time.Second)

// sameTurn reports whether the times of two equal texts allow them to be one
// message. A repeated one is a turn of its own. When in doubt a text is kept
// twice, because leaving one out loses it.
func (a *agyRecord) sameTurn(b *agyRecord) bool {
	rows := a.row != nil && b.row != nil && a.row.step > 0 && b.row.step > 0
	switch {
	case rows && a.row.step == b.row.step:
		return true
	case a.sent > 0 && b.sent > 0:
		return a.sent == b.sent
	case rows:
		return a.row.grew(b.row)
	}
	inTime := func(a, b *agyRecord) bool {
		if a.sent == 0 {
			return true
		}
		if b.row != nil && b.row.step > 0 && b.row.agent == "" { // the step is the prompt
			return a.sent-b.row.step <= agyClockSlack && b.row.step-a.sent <= agyClockSlack
		}
		return a.sent <= b.latest+agyClockSlack
	}
	return inTime(a, b) && inTime(b, a)
}

// holds reports whether r is one of several messages in the text of a.
func (a *agyRecord) holds(r *agyRecord) bool {
	if a.words == r.words || !strings.Contains(a.lines, r.lines) || (a.sent > 0 && r.sent > 0) {
		return false
	}
	if a.row != nil && a.row.step > 0 && r.row != nil && r.row.step > 0 {
		return a.row.step == r.row.step || a.row.index == r.row.index
	}
	return r.sent <= a.latest+agyClockSlack
}

// records merges the text of all copies.
func (s *agySession) records() ([]Record, error) {
	var merged []agyRecord
	for _, c := range s.copies {
		more, err := c.records()
		if err != nil {
			return nil, err
		}
		merged = mergeAgyRecords(merged, more)
	}
	records := make([]Record, len(merged))
	for i, r := range merged {
		records[i] = r.Record
		records[i].SessionID, records[i].Project, records[i].Title = s.info.SessionID, s.info.Project, s.info.Title
	}
	if strings.TrimSpace(s.info.Title) == "" {
		title := firstUserTitle(records)
		for i := range records {
			records[i].Title = title
		}
	}
	return records, nil
}

// records merges the copy's FTS text with the prompts in history.jsonl, since
// either can have prompts that the other lacks.
func (s *agyCopy) records() ([]agyRecord, error) {
	rows, err := s.db.Query(`
		SELECT COALESCE(CAST(chunk_index AS INTEGER), 0), COALESCE(CAST(last_modified_time AS INTEGER), 0),
			COALESCE(CAST(last_step_created_at AS INTEGER), 0), COALESCE(user_body, ''), COALESCE(agent_body, '')
		FROM conversations_fts WHERE conversation_id = ?
		ORDER BY CAST(chunk_index AS INTEGER), rowid`, s.info.SessionID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var text, prompts []agyRecord
	for rows.Next() {
		var row agyRow
		var modified int64
		var user, agent string
		if err := rows.Scan(&row.index, &modified, &row.step, &user, &agent); err != nil {
			return nil, err
		}
		pair := []agyRecord{newAgyRecord("user", user), newAgyRecord("assistant", agent)}
		row.user, row.agent = pair[0].words, pair[1].words
		for _, r := range pair {
			if r.words == "" {
				continue
			}
			r.row, r.Timestamp, r.latest = &row, s.info.LastTs, s.textNs
			if modified > 0 {
				r.latest, r.guess = modified, modified
			}
			if row.step > 0 {
				r.latest, r.Timestamp = row.step, row.step/int64(time.Second)
			}
			text = append(text, r)
		}
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	// Rows written together say nothing about the order of their messages.
	if len(text) > 0 && !slices.ContainsFunc(text, func(r agyRecord) bool { return r.guess != text[0].guess }) {
		for i := range text {
			text[i].guess = 0
		}
	}
	for _, p := range s.history {
		r := newAgyRecord("user", p.Display)
		r.Timestamp, r.latest = s.info.LastTs, s.lastNs
		if p.Timestamp > 0 {
			r.Timestamp = p.Timestamp / 1000
			r.sent = time.UnixMilli(p.Timestamp).UnixNano()
			r.latest = r.sent
		}
		prompts = append(prompts, r)
	}
	records := mergeAgyRecords(text, prompts)
	for i := len(records) - 1; i >= 0; i-- {
		if r := &records[i]; r.Role == "user" {
			if r.when() == 0 && s.lastUser > 0 {
				r.guess = min(s.lastUser, r.latest)
			}
			break
		}
	}
	return records, nil
}

// mergeAgyRecords adds the records of more that base doesn't have. The lists are
// in conversation order but share no message IDs, so it pairs up equal texts,
// and lines that are part of a longer text, since one row can hold several
// messages, if their times allow it. An unpaired record goes between its paired neighbors, by time.
func mergeAgyRecords(base, more []agyRecord) []agyRecord {
	base = slices.Clone(base)
	hasPrompts := slices.ContainsFunc(base, func(r agyRecord) bool { return r.Role == "user" })
	for i := range base {
		base[i].paired = false
	}
	pairs := make([]int, len(more)) // index in base, or -1
	// find looks after the preceding pair first, to keep repeated texts in order.
	find := func(k int, match func(b *agyRecord) bool) int {
		next := 0
		for _, i := range pairs[:k] {
			next = max(next, i+1)
		}
		for n := range base {
			i := (next + n) % len(base)
			if base[i].Role == more[k].Role && match(&base[i]) {
				return i
			}
		}
		return -1
	}
	for k := range more {
		r := &more[k]
		pairs[k] = find(k, func(b *agyRecord) bool { return !b.paired && b.words == r.words && b.sameTurn(r) })
		if pairs[k] < 0 {
			continue
		}
		b := &base[pairs[k]]
		b.paired = true
		b.sent, b.guess = cmp.Or(b.sent, r.sent), cmp.Or(b.guess, r.guess)
		if b.row == nil {
			b.row = r.row
		}
		if b.sent > 0 { // the row's time is that of the last reply
			b.Timestamp = b.sent / int64(time.Second)
		}
	}
	for k := range more {
		if r := &more[k]; pairs[k] < 0 {
			if pairs[k] = find(k, func(b *agyRecord) bool { return b.holds(r) }); pairs[k] >= 0 {
				b := &base[pairs[k]]
				b.guess = cmp.Or(b.guess, r.when())
			}
		}
	}

	added := make([][]agyRecord, len(base)+1) // by the index in base they go before
	low, placed := 0, false
	for k, r := range more {
		if i := pairs[k]; i >= 0 {
			low, placed = max(low, i+1), true
			continue
		}
		high := len(base)
		for _, i := range pairs[k+1:] {
			if i >= low {
				high = i
				break
			}
		}
		at := low
		when := r.when()
		// A reply stays with the prompt it follows, or without a time, with whatever
		// it follows.
		if r.Role == "user" || !placed || (when > 0 && k > 0 && more[k-1].Role != "user") {
			t, exact := when, true
			if t == 0 {
				t, exact = r.latest, false
			}
			for i := low; i < high; i++ {
				if when := base[i].when(); when > t {
					break
				} else if when == 0 {
					// Without prompts in base, its replies answer these ones.
					if (!exact && base[i].latest > t) || (exact && !hasPrompts && base[i].latest >= t) {
						break
					}
				}
				at = i + 1
			}
		}
		// Nothing comes between a prompt and its replies.
		for at > 0 && at < high && base[at].Role != "user" &&
			(r.Role == "user" || when == 0 || base[at].when() <= when) {
			at++
		}
		added[at] = append(added[at], r)
		low, placed = at, true
	}
	merged := make([]agyRecord, 0, len(base)+len(more))
	for i, records := range added {
		merged = append(merged, records...)
		if i < len(base) {
			merged = append(merged, base[i])
		}
	}
	return merged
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
