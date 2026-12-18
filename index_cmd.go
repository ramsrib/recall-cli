// `recall index`: the indexing pass, its progress output, and its run history.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"text/tabwriter"
	"time"
	"unsafe"

	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/index"
	"github.com/ramsrib/recall-cli/internal/store"
)

// exitLocked is `recall index`'s exit status when another index run holds the
// lock (EX_TEMPFAIL: nothing is wrong, try again later).
const exitLocked = 75

func runIndex(args []string) {
	fs := flag.NewFlagSet("index", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "Usage: recall index [flags]")
		fmt.Fprintln(os.Stderr, "Updates searchable text from disk, then fills in pending embeddings. If Ollama is unreachable, text stays searchable and the run exits 0. See --history for pending counts and errors.")
		fmt.Fprintln(os.Stderr, "OLLAMA_HOST accepts an HTTP or HTTPS URL, or a bare host with port 11434 by default.")
		fs.PrintDefaults()
	}
	model := fs.String("model", "", "embedding model (default: $RECALL_EMBED_MODEL, else index's current model, else qwen3-embedding:0.6b)")
	history := fs.Bool("history", false, "list recent index runs instead of indexing")
	limit := fs.Int("limit", 20, "with --history: max runs")
	pretty := fs.Bool("pretty", false, "with --history: human-readable table (default output is compact JSON)")
	asJSON := fs.Bool("json", false, "print the run record to stdout even when stdout is a terminal")
	_ = fs.Parse(args)
	if fs.NArg() > 0 {
		usageErr(fmt.Errorf("unexpected arguments for index: %s", strings.Join(fs.Args(), " ")))
	}
	// The run record is for machines: printed when stdout is a pipe or file
	// (a script, an agent, a log), not onto a person's terminal, where it would
	// land in the middle of the progress output. --json forces it, for agents
	// whose harness runs commands in a pseudo-terminal.
	emitRecord = *asJSON || !isTerminal(os.Stdout)
	if *history {
		runIndexHistory(*limit, *pretty)
		return
	}

	em := embed.New(*model)
	tty := isTerminal(os.Stderr)
	run := store.IndexRun{StartedAt: time.Now().Unix(), Model: em.Model, Host: em.Host(), Interactive: tty}
	start := time.Now()

	// Report a run record even when this process cannot start work.
	unlock, holder, err := lockIndex()
	if err != nil {
		failRun(nil, &run, start, err)
	}
	if unlock == nil {
		run.Status = "locked"
		run.DurationMs = time.Since(start).Milliseconds()
		if path, err := store.DefaultPath(); err == nil {
			store.RecordLockedRun(path, &run, *model == "" && os.Getenv("RECALL_EMBED_MODEL") == "")
		}
		printIndexRun(&run)
		who := "another `recall index`"
		if holder != "" {
			who += " (pid " + holder + ")"
		}
		fmt.Fprintf(os.Stderr, "recall: %s is already running; the index will be current when it finishes\n", who)
		os.Exit(exitLocked)
	}
	defer unlock()
	st, err := tryOpenStore()
	if err != nil {
		unlock()
		failRun(nil, &run, start, err)
	}
	defer st.Close()
	// When neither --model nor RECALL_EMBED_MODEL was set, inherit the index's
	// current model so a plain scheduled `recall index` does not silently undo
	// a manual model switch.
	if *model == "" && os.Getenv("RECALL_EMBED_MODEL") == "" {
		if recorded, err := st.GetMeta("embed_model"); err == nil && recorded != "" {
			em = embed.New(recorded)
			run.Model = em.Model
		}
	}
	if err := st.InterruptAbandonedIndexRuns(); err != nil {
		fmt.Fprintln(os.Stderr, "recall: warning: failed to reconcile interrupted index runs: "+err.Error())
	}
	if err := st.RepairEmptyEmbeddings(); err != nil {
		failRun(st, &run, start, err)
	}

	// Ctrl-C keeps committed text and embedding batches. A second Ctrl-C kills outright.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	go func() { <-ctx.Done(); stop() }()

	p := newProgress(tty, em)
	checkpoint := func(stats index.Stats) *store.IndexRun {
		recordStats(&run, stats)
		run.Status = "running"
		run.DurationMs = time.Since(start).Milliseconds()
		return &run
	}
	stats, err := index.Run(ctx, st, em, run.StartedAt, p, checkpoint)
	p.done()

	recordStats(&run, stats)
	switch {
	case ctx.Err() != nil:
		run.Status = "interrupted"
	case err != nil:
		run.Status, run.Error = "error", err.Error()
	default:
		run.Status = "ok"
	}
	finishRun(st, &run, start)
	summarize(st, run, em.Model)

	switch run.Status {
	case "interrupted":
		fmt.Fprintln(os.Stderr, "interrupted: committed text and embeddings are kept; run `recall index` again to do the rest")
		unlock()
		st.Close()
		os.Exit(130)
	case "error":
		unlock()
		st.Close()
		fatal(err)
	}
}

func recordStats(run *store.IndexRun, stats index.Stats) {
	run.New, run.Appended, run.Changed = stats.New, stats.Appended, stats.Changed
	run.Remodeled, run.Skipped, run.Deleted = stats.Remodeled, stats.Skipped, stats.Deleted
	run.Chunks, run.EmbedMs = stats.Chunks, stats.Embed.Milliseconds()
	run.PendingChunks, run.EmbedError, run.TextCompletedAt = stats.PendingChunks, stats.EmbedError, stats.TextCompletedAt
	run.Files = make([]store.RunFile, len(stats.Files))
	for i, f := range stats.Files {
		run.Files[i] = store.RunFile{
			Path: f.Path, How: f.How, Chunks: f.Chunks,
			Ms: f.Took.Milliseconds(), EmbedMs: f.Embed.Milliseconds(),
		}
	}
}

// tryOpenStore opens the default index DB, returning the error instead of exiting.
func tryOpenStore() (*store.Store, error) {
	path, err := store.DefaultPath()
	if err != nil {
		return nil, err
	}
	return store.Open(path)
}

// failRun ends a run that could not start: it reports the error as the run
// record and exits 1.
func failRun(st *store.Store, run *store.IndexRun, start time.Time, err error) {
	run.Status, run.Error = "error", err.Error()
	finishRun(st, run, start)
	fatal(err)
}

// emitRecord says whether finishRun prints the run record (see runIndex).
var emitRecord bool

// finishRun stamps the run's duration, records it if st is non-nil
// (best-effort: a failure to log must not change the run's outcome), and,
// when emitRecord is set, prints it to stdout as compact JSON for scripts and
// agents. Progress and the summary go to stderr.
func finishRun(st *store.Store, run *store.IndexRun, start time.Time) {
	logIndexRun(st, run, start)
	printIndexRun(run)
}

func printIndexRun(run *store.IndexRun) {
	if emitRecord {
		_ = json.NewEncoder(os.Stdout).Encode(run)
	}
}

func logIndexRun(st *store.Store, run *store.IndexRun, start time.Time) {
	run.DurationMs = time.Since(start).Milliseconds()
	if st != nil {
		if err := st.LogIndexRun(run); err != nil {
			fmt.Fprintln(os.Stderr, "recall: warning: failed to log index run: "+err.Error())
		}
	}
}

// summarize prints the end-of-run summary to stderr.
func summarize(st *store.Store, run store.IndexRun, model string) {
	took := fmtDur(time.Duration(run.DurationMs) * time.Millisecond)
	if run.EmbedMs > 0 {
		took += " (" + fmtDur(time.Duration(run.EmbedMs)*time.Millisecond) + " embedding)"
	}
	// Only the counts that happened; "unchanged" always, as the denominator.
	var parts []string
	for _, c := range []struct {
		n    int
		what string
	}{
		{run.New, "new"}, {run.Appended, "appended"}, {run.Changed, "changed"},
		{run.Remodeled, "embedded (unchanged text)"}, {run.Deleted, "deleted"},
	} {
		if c.n > 0 {
			parts = append(parts, fmtInt(c.n)+" "+c.what)
		}
	}
	parts = append(parts, fmtInt(run.Skipped)+" unchanged")
	fmt.Fprintf(os.Stderr, "\n%s in %s: %s · %s embedded\n",
		map[string]string{"ok": "done", "interrupted": "stopped", "error": "failed"}[run.Status], took,
		strings.Join(parts, ", "), plural(run.Chunks, "chunk"))
	if run.PendingChunks > 0 {
		waiting := plural(run.PendingChunks, "chunk") + " waiting for embeddings"
		switch {
		case run.EmbedError != "":
			waiting += ": " + strings.Join(strings.Fields(run.EmbedError), " ")
		case run.Status == "interrupted":
			waiting += ": interrupted"
		}
		fmt.Fprintln(os.Stderr, waiting)
	}
	files, chunks := mustCounts(st)
	fmt.Fprintf(os.Stderr, "index holds %s sessions, %s chunks\n", fmtInt(files), fmtInt(chunks))
	if mc, err := st.ModelCounts(); err == nil && len(mc) > 1 {
		fmt.Fprintf(os.Stderr, "embedding models in index:\n")
		for m, n := range mc {
			fmt.Fprintf(os.Stderr, "  %-24s %d files\n", m, n)
		}
		fmt.Fprintf(os.Stderr, "re-run `recall index` to bring all files onto %s.\n", model)
	}
}

func runIndexHistory(limit int, pretty bool) {
	st := openStore()
	defer st.Close()
	runs, err := st.RecentIndexRuns(limit)
	if err != nil {
		fatal(err)
	}
	if !pretty {
		_ = json.NewEncoder(os.Stdout).Encode(runs)
		return
	}
	if len(runs) == 0 {
		fmt.Fprintln(os.Stderr, "no index runs logged yet")
		return
	}
	w := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
	fmt.Fprintln(w, "DATETIME\tSTATUS\tTOOK\tEMBED\tNEW\tAPPENDED\tCHANGED\tREMODELED\tCHUNKS\tPENDING\tHOST\tSLOWEST\tEMBED ERROR")
	for _, r := range runs {
		slow := ""
		if len(r.Files) > 0 {
			f := r.Files[0]
			slow = fmt.Sprintf("%s (%s, %s chunks)", truncate(filepath.Base(f.Path), 24),
				fmtDur(time.Duration(f.Ms)*time.Millisecond), fmtInt(f.Chunks))
		}
		fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%s\t%s\t%s\t%s\t%s\n",
			time.Unix(r.StartedAt, 0).Format("2006-01-02 15:04"), r.Status,
			fmtDur(time.Duration(r.DurationMs)*time.Millisecond), fmtDur(time.Duration(r.EmbedMs)*time.Millisecond),
			r.New, r.Appended, r.Changed, r.Remodeled, fmtInt(r.Chunks), fmtInt(r.PendingChunks), shortHost(r.Host), slow,
			strings.Join(strings.Fields(r.EmbedError), " "))
	}
	_ = w.Flush()
}

// lockIndex makes `recall index` single-instance. Two passes over the same DB
// would embed the same files twice and contend on SQLite's write lock: a
// manual run alongside the scheduled one, say, or a GUI client's refresh. The
// lock is a flock on a file next to the DB, so the kernel drops it when the
// process exits, however it exits. The holder writes its pid into the file for
// the message a refused run prints.
//
// If another run holds the lock, unlock is nil and holder is that run's pid,
// or "" if it isn't known yet (or names a process that is gone).
func lockIndex() (unlock func(), holder string, err error) {
	dbPath, err := store.DefaultPath()
	if err != nil {
		return nil, "", err
	}
	f, err := os.OpenFile(filepath.Join(filepath.Dir(dbPath), "index.lock"), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, "", err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		defer f.Close()
		if !errors.Is(err, syscall.EWOULDBLOCK) {
			return nil, "", err
		}
		b := make([]byte, 16)
		n, _ := f.ReadAt(b, 0)
		pid, perr := strconv.Atoi(strings.TrimSpace(string(b[:n])))
		if perr != nil || pid <= 0 || syscall.Kill(pid, 0) == syscall.ESRCH {
			return nil, "", nil
		}
		return nil, strconv.Itoa(pid), nil
	}
	_ = f.Truncate(0)
	_, _ = f.WriteAt([]byte(strconv.Itoa(os.Getpid())+"\n"), 0)
	var once sync.Once
	return func() {
		once.Do(func() {
			_ = f.Truncate(0) // so a later refused run never names this pid
			f.Close()
		})
	}, "", nil
}

// --- progress ---------------------------------------------------------------

// heartbeat is how often line mode reports a file that is still embedding.
const heartbeat = 15 * time.Second

// progress prints index events to stderr. On a terminal, the file in flight
// is one line rewritten in place and every finished file gets a permanent
// line. Anywhere else (an agent, a log, a GUI client reading lines), output
// is plain lines: one per finished file, plus a heartbeat every few seconds
// for a file that takes long, so a slow pass never looks hung and a fast one
// stays short. A ticker keeps both going while a single embedding request is
// slow, since no event arrives until it returns.
type progress struct {
	tty  bool
	em   *embed.Client
	stop chan struct{}

	mu     sync.Mutex // guards the rest; Run's goroutine and the ticker both print
	todo   int
	i      int
	path   string
	msg    string    // what the file in flight is doing
	active bool      // a file is in flight
	since  time.Time // when it started
	last   time.Time // when line mode last printed anything
	live   bool      // a rewritable line is on screen
}

func newProgress(tty bool, em *embed.Client) *progress {
	p := &progress{tty: tty, em: em, stop: make(chan struct{}), last: time.Now()}
	go func() {
		t := time.NewTicker(time.Second)
		defer t.Stop()
		for {
			select {
			case <-p.stop:
				return
			case <-t.C:
				p.mu.Lock()
				if p.active {
					p.status()
				}
				p.mu.Unlock()
			}
		}
	}()
	return p
}

func (p *progress) Planned(todo, total int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.todo = todo
	if todo == 0 {
		p.println(fmt.Sprintf("text is up to date for all %s sessions", fmtInt(total)))
		return
	}
	p.println(fmt.Sprintf("indexing text for %s of %s sessions", fmtInt(todo), fmtInt(total)))
}

func (p *progress) Embedding(todo int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.todo = todo
	p.println(fmt.Sprintf("embedding pending chunks for %s with %s on %s",
		plural(todo, "session"), p.em.Model, shortHost(p.em.Host())))
}

func (p *progress) Started(i int, path, _ string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.i, p.path, p.since, p.active, p.msg = i, path, time.Now(), true, "reading"
	p.status()
}

func (p *progress) Embedded(done, total int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.msg = fmt.Sprintf("embedding %s/%s chunks", fmtInt(done), fmtInt(total))
	if total > 0 {
		p.msg += fmt.Sprintf(" (%d%%)", done*100/total)
	}
	p.status()
}

func (p *progress) Finished(i int, f index.FileStat) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.active = false
	what := plural(f.Chunks, "chunk")
	switch {
	case f.How == "appended" && f.Chunks == 0: // grew, but only by tool calls and the like
		what = "no new text"
	case f.How == "appended":
		what = "+" + what
	case f.How == "remodeled":
		f.How = "embedded"
	}
	p.println(fmt.Sprintf("  %s  %-9s %14s %7s  %s", p.counter(i), f.How, what, fmtDur(f.Took), trimHome(f.Path)))
}

// Note comes between files: before the first, after the last, or in place of
// Finished for a file that was skipped. Either way no file is in flight.
func (p *progress) Note(msg string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.active = false
	p.println("  note: " + msg)
}

// done stops the ticker and removes the rewritable line.
func (p *progress) done() {
	close(p.stop)
	p.mu.Lock()
	defer p.mu.Unlock()
	p.active = false
	p.clear()
}

func (p *progress) counter(i int) string {
	w := len(strconv.Itoa(p.todo))
	return fmt.Sprintf("[%*d/%d]", w, i, p.todo)
}

// status reports the file in flight: rewritten in place on a terminal, a
// heartbeat line elsewhere. Callers hold p.mu.
func (p *progress) status() {
	line := fmt.Sprintf("  %s  %s  %s  %s", p.counter(p.i), p.msg, fmtDur(time.Since(p.since)), trimHome(p.path))
	if p.tty {
		fmt.Fprint(os.Stderr, "\r\033[K"+fitWidth(line, termWidth()))
		p.live = true
		return
	}
	if time.Since(p.last) >= heartbeat && time.Since(p.since) >= heartbeat {
		p.println(line)
	}
}

// println prints a permanent line. Callers hold p.mu.
func (p *progress) println(line string) {
	p.clear()
	fmt.Fprintln(os.Stderr, line)
	p.last = time.Now()
}

// clear removes the rewritable line, if one is showing. Callers hold p.mu.
func (p *progress) clear() {
	if p.live {
		fmt.Fprint(os.Stderr, "\r\033[K")
		p.live = false
	}
}

// --- formatting -------------------------------------------------------------

func isTerminal(f *os.File) bool {
	fi, err := f.Stat()
	return err == nil && fi.Mode()&os.ModeCharDevice != 0
}

// termWidth is stderr's terminal width in columns, 80 if unknown.
func termWidth() int {
	var ws struct{ Row, Col, X, Y uint16 }
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, os.Stderr.Fd(),
		uintptr(syscall.TIOCGWINSZ), uintptr(unsafe.Pointer(&ws)))
	if errno != 0 || ws.Col == 0 {
		return 80
	}
	return int(ws.Col)
}

// fitWidth shortens s to fit in width columns, dropping the middle of it: a
// line that wraps can't be rewritten in place.
func fitWidth(s string, width int) string {
	r := []rune(s)
	if len(r) < width {
		return s
	}
	if width < 8 { // too narrow to elide sensibly
		return string(r[:max(width-1, 0)])
	}
	keep := width - 2
	head := keep * 2 / 3
	return string(r[:head]) + "…" + string(r[len(r)-(keep-head):])
}

// plural formats a count with its noun: "1 chunk", "1,048 chunks".
func plural(n int, noun string) string {
	if n == 1 {
		return "1 " + noun
	}
	return fmtInt(n) + " " + noun + "s"
}

func fmtDur(d time.Duration) string {
	switch {
	case d < time.Minute:
		return fmt.Sprintf("%.1fs", d.Seconds())
	case d < time.Hour:
		return fmt.Sprintf("%dm%02ds", int(d.Minutes()), int(d.Seconds())%60)
	default:
		return fmt.Sprintf("%dh%02dm", int(d.Hours()), int(d.Minutes())%60)
	}
}

// fmtInt formats n with thousands separators.
func fmtInt(n int) string {
	s := strconv.Itoa(n)
	for i := len(s) - 3; i > 0 && s[i-1] != '-'; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}

func shortHost(h string) string {
	return strings.TrimPrefix(strings.TrimPrefix(h, "http://"), "https://")
}

func trimHome(p string) string {
	if h, err := os.UserHomeDir(); err == nil {
		if rel := strings.TrimPrefix(p, h); rel != p {
			return "~" + rel
		}
	}
	return p
}
