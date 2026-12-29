// Package index performs the incremental indexing pass across all sources.
package index

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/ramsrib/recall-cli/internal/adapter"
	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/store"
)

// embedBatch is how many chunks we send to Ollama per request.
const embedBatch = 64

// runFiles caps the number of file stats stored in an index run.
const runFiles = 10

// currentParseVersion identifies the rules that turn a file into chunks:
// transcript cleaning, message timestamps, Codex fork metadata, and chunk
// boundaries. Bump it when those rules change so the next pass re-reads every
// file once even though the files themselves are unchanged.
// Version 2 added Codex fork IDs and per-line timestamps; version 3 added
// transcript cleaning and boundary-aware chunking for all sources.
const currentParseVersion = 3

// fileCursor is what files.cursor holds: the parse cursor plus the manifest
// row it was written with. A recall build that predates cursors re-indexes a
// file without touching this column, so a cursor whose row has since changed
// is stale and must not be resumed from.
type fileCursor struct {
	adapter.Cursor
	MtimeNs   int64 `json:"mtime_ns"`
	Size      int64 `json:"size"`
	IndexedAt int64 `json:"indexed_at"`
	// Chunks is how many chunks the file had once this cursor was written.
	// It catches the one rewrite the row stamp can't: an old build that
	// stamps the row identically (same second, same stat) but indexed more.
	Chunks int `json:"chunks"`
	// ParseVersion invalidates older parsed text/chunking rules so affected
	// files reparse once while reusing vectors for unchanged chunks.
	ParseVersion int `json:"parse_version,omitempty"`
}

// agyParseVersion merges the prompts in history.jsonl with those in FTS, and
// uses the time of each FTS row.
const agyParseVersion = 5

func requiredParseVersion(source string) int {
	if source == adapter.SourceAgy {
		return agyParseVersion
	}
	return currentParseVersion
}

func cursorParseVersion(raw string) int {
	if raw == "" {
		return 0
	}
	var fc fileCursor
	if json.Unmarshal([]byte(raw), &fc) != nil {
		return 0
	}
	return fc.ParseVersion
}

// Stats counts text updates and embeddings committed by the run.
type Stats struct {
	New, Appended, Changed, Remodeled, Skipped, Deleted, Chunks int
	TextCompletedAt                                             int64
	PendingChunks                                               int
	EmbedError                                                  string
	// Embed is the time spent waiting on the embedder, the part a remote
	// OLLAMA_HOST moves off this machine.
	Embed time.Duration
	Files []FileStat // up to runFiles entries, slowest first
}

// FileStat is what indexing one file cost.
type FileStat struct {
	Path, Source string
	How          string // new | appended | changed | remodeled
	Chunks       int
	Took, Embed  time.Duration
	order        int // indexing order breaks ties between equal durations
	dims         int // size of the vectors the embedder returned
}

// Progress receives a pass's events as they happen, all from Run's goroutine.
type Progress interface {
	// Planned reports how many of the files on disk need indexing.
	Planned(todo, total int)
	// Embedding announces the number of files with pending vectors.
	Embedding(todo int)
	// Started announces the i-th (1-based) file to index, before it is read.
	Started(i int, path, source string)
	// Embedded reports chunks embedded so far for the current file. The
	// first call, with done == 0, comes once the file is read and chunked.
	Embedded(done, total int)
	// Finished reports the current file as written to the index.
	Finished(i int, f FileStat)
	// Note is anything else worth telling the user.
	Note(msg string)
}

// Checkpoint builds a run record from committed or about-to-commit progress.
// The first record establishes the run ID. Later records replace that row.
type Checkpoint func(Stats) *store.IndexRun

type Options struct {
	// EmbedExec embeds exec sessions too. The request is saved until that is done
	// (store.ExecRequested), and a run without it cancels an earlier one.
	EmbedExec bool
}

// Run commits text first, then fills in missing vectors in resumable batches.
func Run(ctx context.Context, st *store.Store, em *embed.Client, now int64, p Progress, checkpoint Checkpoint) (Stats, error) {
	return RunWithOptions(ctx, st, em, now, p, checkpoint, Options{})
}

func RunWithOptions(ctx context.Context, st *store.Store, em *embed.Client, now int64, p Progress, checkpoint Checkpoint, opts Options) (stats Stats, runErr error) {
	if err := em.ValidateModel(); err != nil {
		return stats, err
	}
	prev, err := st.CurrentModel()
	if err != nil {
		return stats, err
	}
	if err := st.RequestModel(em.Model, opts.EmbedExec); err != nil {
		return stats, err
	}
	if prev != "" && prev != em.Model {
		p.Note(fmt.Sprintf("switching embedding model %q → %q; chunks on the old model will be re-embedded", prev, em.Model))
	}
	if recorded, err := st.GetMeta("embed_model"); err == nil && recorded != "" && recorded != prev && em.Model == prev {
		p.Note(fmt.Sprintf("the index names %q as its model but has no vectors from it; using %q (pass --model to switch)", recorded, prev))
	}
	// The old model stays current until the new one has vectors, which a mistyped
	// or missing one never gets. So the text pass prefers the old model's vectors
	// for unchanged text.
	textModel := prev
	if prev == "" {
		textModel = em.Model
	}
	defer func() {
		var err error
		stats.PendingChunks, err = st.PendingChunksAll(em.Model, opts.EmbedExec)
		if runErr == nil {
			runErr = err
		}
	}()

	sessionManifest, sessionErr := st.SessionsManifest()
	disc, err := adapter.Discover()
	if err != nil {
		return stats, err
	}
	defer disc.Close()
	files := disc.Files
	var scanErrs []string
	for _, src := range []string{adapter.SourceClaude, adapter.SourceCodex, adapter.SourceAgy, adapter.SourceMemory} {
		if scanErr := disc.Incomplete[src]; scanErr != nil {
			scanErrs = append(scanErrs, fmt.Sprintf("%s: %v", src, scanErr))
			p.Note(fmt.Sprintf("skipping %s deletions after scan error: %v", src, scanErr))
		}
	}
	manifest, err := st.Manifest()
	if err != nil {
		return stats, err
	}
	manifestByBase := make(map[string]string, len(manifest))
	outdated := make(map[string]string) // sessions to leave alone, by base
	for path, fm := range manifest {
		base := adapter.RolloutBase(path, fm.Source)
		if disc.Outdated(path, fm.Source, fm.Size) {
			outdated[base] = path
		}
		if base != path || manifestByBase[base] == "" {
			manifestByBase[base] = path
		}
	}

	// Plan from the stamps so progress can say how much of the pass is left.
	type job struct {
		sf        adapter.SessionFile
		mt, sz    int64
		m         store.FileMeta
		indexed   bool
		reuseFrom string
	}
	var todo []job
	present := make(map[string]bool, len(files))
	unchanged := make(map[string]bool)
	skippedBase := make(map[string]bool)
	var unread []string // transcripts whose text is missing or out of date
	for _, sf := range files {
		if err := ctx.Err(); err != nil {
			return stats, err
		}
		present[sf.Path] = true
		mt, sz, _, err := sf.Stamp()
		if err != nil {
			skippedBase[adapter.RolloutBase(sf.Path, sf.Source)] = true
			if !errors.Is(err, os.ErrNotExist) { // deleted since discovery
				p.Note(fmt.Sprintf("skip %s: %v", trimHome(sf.Path), err))
				unread = append(unread, trimHome(sf.Path))
			}
			continue
		}
		m, indexed := manifest[sf.Path]
		if kept := outdated[adapter.RolloutBase(sf.Path, sf.Source)]; kept != "" {
			unchanged[kept] = true
			stats.Skipped++
			continue
		}
		needsReparse := cursorParseVersion(m.Cursor) < requiredParseVersion(sf.Source)
		if indexed && !needsReparse && m.MtimeNs == mt && m.Size == sz {
			unchanged[sf.Path] = true
			stats.Skipped++
			continue
		}
		reuseFrom := ""
		if !indexed {
			if prevPath := manifestByBase[adapter.RolloutBase(sf.Path, sf.Source)]; prevPath != "" && prevPath != sf.Path {
				reuseFrom = prevPath
			}
		}
		todo = append(todo, job{sf, mt, sz, m, indexed, reuseFrom})
	}
	p.Planned(len(todo), len(files))

	written := make(map[string]FileStat, len(todo))
	for i, j := range todo {
		if err := ctx.Err(); err != nil {
			return stats, err
		}
		p.Started(i+1, j.sf.Path, j.sf.Source)
		f, err := indexFile(ctx, st, textModel, now, j.sf, j.mt, j.sz, j.m, j.indexed, j.reuseFrom, p)
		if errors.Is(err, errSkip) || errors.Is(err, errUnread) {
			skippedBase[adapter.RolloutBase(j.sf.Path, j.sf.Source)] = true
			if j.reuseFrom != "" {
				scanErrs = append(scanErrs, fmt.Sprintf("replacement %s failed to parse; kept %s", trimHome(j.sf.Path), trimHome(j.reuseFrom)))
			} else if errors.Is(err, errUnread) {
				unread = append(unread, trimHome(j.sf.Path))
			}
			continue
		}
		if err != nil {
			return stats, err
		}
		switch f.How {
		case "new":
			stats.New++
		case "appended":
			stats.Appended++
		default:
			stats.Changed++
		}
		p.Finished(i+1, f)
		f.Chunks = 0 // run history counts vectors written, not text chunks
		f.order = len(written)
		written[f.Path] = f
		stats.recordFile(f)
	}

	for path, fm := range manifest {
		if !present[path] {
			if disc.Incomplete[fm.Source] != nil || skippedBase[adapter.RolloutBase(path, fm.Source)] {
				continue
			}
			if err := ctx.Err(); err != nil {
				return stats, err
			}
			if err := st.DeleteFile(path); err != nil {
				return stats, err
			}
			stats.Deleted++
		}
	}

	if err := ctx.Err(); err != nil {
		return stats, err
	}
	if err := st.SetEmptyFilesModel(em.Model); err != nil {
		return stats, err
	}
	if len(unread) > 0 {
		list := strings.Join(unread[:min(len(unread), 3)], ", ")
		if more := len(unread) - 3; more > 0 {
			list += fmt.Sprintf(" and %d more", more)
		}
		scanErrs = append(scanErrs, "could not read "+list)
	}
	// Searches warn about an index with no recent complete pass, so a pass that
	// missed any text must not count as one.
	if len(scanErrs) == 0 {
		stats.TextCompletedAt = time.Now().Unix()
	}

	// Keep the sessions registry (what `recall list` reads) in sync with disk.
	if sessionErr == nil {
		sessionErr = refreshSessions(ctx, st, disc, sessionManifest)
	}
	if sessionErr != nil {
		if ctx.Err() != nil {
			return stats, ctx.Err()
		}
		p.Note(fmt.Sprintf("session registry refresh failed: %v", sessionErr))
	}
	if err := ctx.Err(); err != nil {
		return stats, err
	}
	if err := st.SyncFileModesFromSessions(); err != nil {
		return stats, fmt.Errorf("sync indexed session modes: %w", err)
	}
	var pending []store.PendingFile
	countPending := func() error {
		var err error
		pending, err = st.PendingFiles(em.Model, opts.EmbedExec)
		stats.PendingChunks = 0
		for _, file := range pending {
			stats.PendingChunks += file.Chunks
		}
		return err
	}
	if err := countPending(); err != nil {
		return stats, err
	}
	if checkpoint != nil {
		if err := st.LogIndexRun(checkpoint(stats)); err != nil {
			p.Note(fmt.Sprintf("failed to record text checkpoint: %v", err))
			checkpoint = nil
		}
	}
	// Whatever happens to the embeddings, a run that missed text has failed.
	textErr := func() error {
		if len(scanErrs) > 0 {
			return fmt.Errorf("incomplete discovery: %s", strings.Join(scanErrs, "; "))
		}
		return nil
	}
	// embedFailed ends the run after the embedder failed. An unreachable Ollama
	// says nothing about the model, so a requested switch stays for the next run.
	// Any other failure ends the switch, and the exit code says so.
	embedFailed := func(embedErr, reported error) (Stats, error) {
		stats.EmbedError = embedErr.Error()
		var unreachable *embed.UnreachableError
		if errors.As(embedErr, &unreachable) {
			return stats, textErr()
		}
		if current, err := st.CurrentModel(); err == nil && current != em.Model {
			if err := st.CancelModelRequest(); err != nil {
				return stats, errors.Join(reported, err)
			}
			if current != "" {
				p.Note(fmt.Sprintf("the switch failed; still using %q (pass --model %s to try again)", current, em.Model))
			}
		}
		return stats, reported
	}
	// dropOtherDims makes chunks with vectors of another size pending again.
	dropOtherDims := func(dims int) error {
		execLeft, err := st.DropOtherDims(em.Model, dims, opts.EmbedExec)
		if execLeft {
			p.Note(fmt.Sprintf("exec sessions still have vectors of %s's old size, which searches skip (pass --embed-exec to replace them)", em.Model))
		}
		return errors.Join(err, countPending())
	}
	recheckDims, err := st.OtherDimsReported(em.Model, opts.EmbedExec)
	if err != nil {
		return stats, err
	}
	if recheckDims {
		if err := em.Validate(); err != nil {
			return embedFailed(err, err)
		}
		vectors, embedErr := em.EmbedDocuments(ctx, []string{"vector size check"})
		if ctx.Err() != nil {
			return stats, ctx.Err()
		}
		if embedErr != nil {
			return embedFailed(embedErr, fmt.Errorf("check vector size: %w", embedErr))
		}
		if err := dropOtherDims(len(vectors[0])); err != nil {
			return stats, err
		}
	}
	if len(pending) == 0 {
		adopted, err := st.AdoptModel(em.Model)
		if err != nil {
			return stats, err
		}
		if !adopted && prev != "" && prev != em.Model {
			p.Note(fmt.Sprintf("nothing to embed yet; searches use %q until there are vectors from %q (exec sessions need --embed-exec)", prev, em.Model))
		}
		if adopted {
			err = st.FinishExecRequest(em.Model)
		}
		return stats, errors.Join(err, textErr())
	}
	if err := em.Validate(); err != nil {
		return embedFailed(err, err)
	}
	order := len(written)
	for round := 1; len(pending) > 0; round++ {
		p.Embedding(len(pending))
		dims := 0
		for i, file := range pending {
			if err := ctx.Err(); err != nil {
				return stats, err
			}
			p.Started(i+1, file.Path, file.Source)
			text := written[file.Path]
			wasSkipped := unchanged[file.Path]
			var checkpointFile func(FileStat) *store.IndexRun
			if checkpoint != nil {
				checkpointFile = func(f FileStat) *store.IndexRun {
					// Do not advance the live stats until the batch commits.
					next := stats
					next.Files = slices.Clone(stats.Files)
					next.recordEmbeddings(f, text, order, wasSkipped)
					return checkpoint(next)
				}
			}
			f, embedErr, err := embedFile(ctx, st, em, file, p, checkpointFile, opts.EmbedExec)
			if total := stats.recordEmbeddings(f, text, order, wasSkipped); total.Path != "" {
				written[file.Path] = total // a second round adds to this one
			}
			order++
			if err != nil {
				return stats, err
			}
			if embedErr != nil {
				return embedFailed(embedErr, fmt.Errorf("embed %s: %w", file.Path, embedErr))
			}
			p.Finished(i+1, f)
			dims = f.dims
		}
		// If the model changed its vector size, the older vectors of files that
		// had nothing pending no longer match and need a second round. One is
		// enough, unless the server can't make up its mind.
		if round == 2 {
			break
		}
		changed, err := st.HasOtherDims(em.Model, dims, opts.EmbedExec)
		if err != nil {
			return stats, err
		}
		if !changed {
			break
		}
		p.Note(fmt.Sprintf("%s now returns vectors of another size; embedding the older chunks again", em.Model))
		if err := dropOtherDims(dims); err != nil {
			return stats, err
		}
	}
	return stats, errors.Join(st.FinishExecRequest(em.Model), textErr())
}

// recordEmbeddings adds one file's embeddings to the run and returns the file's
// total cost, or a zero FileStat if it had none.
func (s *Stats) recordEmbeddings(f, text FileStat, order int, wasSkipped bool) FileStat {
	s.Chunks += f.Chunks
	s.Embed += f.Embed
	s.PendingChunks -= f.Chunks
	f.order = order
	if text.Path != "" {
		f.How, f.order = text.How, text.order
		f.Chunks += text.Chunks
		f.Took += text.Took
		f.Embed += text.Embed
	} else if f.Chunks > 0 {
		if wasSkipped {
			s.Skipped--
		}
		s.Remodeled++
	} else {
		return FileStat{}
	}
	s.recordFile(f)
	return f
}

// recordFile updates the bounded list. When a file gains embedding time, its
// cost can only increase, so paths outside the list need no reconsideration.
func (s *Stats) recordFile(f FileStat) {
	for i, current := range s.Files {
		if current.Path == f.Path {
			s.Files = slices.Delete(s.Files, i, i+1)
			break
		}
	}
	at := len(s.Files)
	for i, current := range s.Files {
		if f.Took > current.Took || (f.Took == current.Took && f.order < current.order) {
			at = i
			break
		}
	}
	if at == runFiles {
		return
	}
	if len(s.Files) < runFiles {
		s.Files = append(s.Files, FileStat{})
	}
	copy(s.Files[at+1:], s.Files[at:])
	s.Files[at] = f
}

// errSkip means a file was passed over this time (already reported through
// Progress.Note); the next pass will retry it.
var errSkip = errors.New("skipped")

// errUnread is errSkip for a transcript that is there but can't be read, such
// as a truncated .zst. The rest of the pass goes on, but it is incomplete.
var errUnread = errors.New("unreadable")

// indexFile parses and stores the text of one file. m and indexed are its
// manifest row as read at the start of the pass.
func indexFile(ctx context.Context, st *store.Store, model string, now int64,
	sf adapter.SessionFile, mt, sz int64, m store.FileMeta, indexed bool, reuseFrom string, p Progress) (FileStat, error) {
	start := time.Now()
	f := FileStat{Path: sf.Path, Source: sf.Source}

	// A transcript that only grew since the last pass (the common case: a
	// live session) gets just its new tail parsed. A rewrite, parser version
	// bump, or missing cursor requires a full read.
	var fc fileCursor
	minVersion := requiredParseVersion(sf.Source)
	appending := sf.SupportsAppend() && indexed && m.Cursor != "" &&
		json.Unmarshal([]byte(m.Cursor), &fc) == nil &&
		fc.ParseVersion >= minVersion &&
		fc.MtimeNs == m.MtimeNs && fc.Size == m.Size && fc.IndexedAt == m.IndexedAt &&
		fc.Chunks == m.Chunks
	cur := adapter.Cursor{}
	if appending {
		cur = fc.Cursor
	}
	recs, next, err := adapter.ParseFrom(sf, cur)
	if errors.Is(err, adapter.ErrRewritten) {
		appending, cur = false, adapter.Cursor{}
		recs, next, err = adapter.ParseFrom(sf, cur)
	}
	if err != nil {
		p.Note(fmt.Sprintf("skip %s: %v", trimHome(sf.Path), err))
		if errors.Is(err, os.ErrNotExist) {
			return f, errSkip // deleted since discovery
		}
		return f, errUnread
	}
	if err := ctx.Err(); err != nil {
		return f, err
	}
	mode := sf.Mode()
	if mode == "" {
		mode = "interactive"
	}
	chunks := chunkRecords(recs)
	total := len(chunks)
	if appending {
		total += m.Chunks
	}
	// Sources without a resumable cursor (agy, memory) still record the version,
	// or every pass would index them again.
	cursor, err := json.Marshal(fileCursor{
		Cursor: next, MtimeNs: mt, Size: sz, IndexedAt: now, Chunks: total, ParseVersion: minVersion,
	})
	if err != nil {
		return f, err
	}
	u := store.FileUpdate{
		Path: sf.Path, Source: sf.Source, EmbedModel: model, Mode: mode, ReuseFromPath: reuseFrom,
		MtimeNs: mt, Size: sz, IndexedAt: now, Cursor: string(cursor), Chunks: chunks,
	}
	if appending {
		retitle := ""
		if next.Title != cur.Title {
			retitle = next.Title
		}
		err = st.AppendFile(u, m, retitle)
	} else {
		err = st.ReplaceFile(u, indexed)
	}
	if errors.Is(err, store.ErrStale) {
		p.Note(fmt.Sprintf("skip %s: %v; the next pass picks it up", trimHome(sf.Path), err))
		return f, errSkip
	}
	if err != nil {
		return f, err
	}

	f.Chunks, f.Took = len(chunks), time.Since(start)
	switch {
	case !indexed:
		f.How = "new"
	case appending:
		f.How = "appended"
	default:
		f.How = "changed"
	}
	return f, nil
}

// embedFile reports embedder failures separately from store errors and cancellation.
func embedFile(ctx context.Context, st *store.Store, em *embed.Client, file store.PendingFile, p Progress,
	checkpoint func(FileStat) *store.IndexRun, includeExec bool) (f FileStat, embedErr, err error) {
	start := time.Now()
	f = FileStat{Path: file.Path, Source: file.Source, How: "remodeled"}
	defer func() { f.Took = time.Since(start) }()
	p.Embedded(0, file.Chunks)
	var afterID int64
	for f.Chunks < file.Chunks {
		if err := ctx.Err(); err != nil {
			return f, nil, err
		}
		batch, err := st.PendingBatchWithOptions(file.Path, em.Model, afterID, embedBatch, includeExec)
		if err != nil {
			return f, nil, err
		}
		if len(batch) == 0 {
			return f, nil, store.ErrStale
		}
		texts := make([]string, len(batch))
		for i, c := range batch {
			texts[i] = formatEmbedInput(c)
		}
		waitStart := time.Now()
		vectors, err := em.EmbedDocuments(ctx, texts)
		f.Embed += time.Since(waitStart)
		if ctx.Err() != nil {
			return f, nil, ctx.Err()
		}
		if err != nil {
			return f, err, nil
		}
		next := f
		next.dims = len(vectors[0])
		next.Chunks += len(batch)
		next.Took = time.Since(start)
		var record *store.IndexRun
		if checkpoint != nil {
			record = checkpoint(next)
		}
		if err := st.SaveEmbeddings(file.Path, em.Model, batch, vectors, next.Chunks == file.Chunks, record); err != nil {
			return f, nil, err
		}
		f = next
		afterID = batch[len(batch)-1].ID
		p.Embedded(f.Chunks, file.Chunks)
	}
	return f, nil, nil
}

func trimHome(p string) string {
	if h, err := os.UserHomeDir(); err == nil {
		if rel := strings.TrimPrefix(p, h); rel != p {
			return "~" + rel
		}
	}
	return p
}
