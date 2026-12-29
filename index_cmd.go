// `recall index`: the indexing pass and its run history.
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
	"strings"
	"syscall"
	"text/tabwriter"
	"time"

	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/index"
	"github.com/ramsrib/recall-cli/internal/store"
)

// exitLocked is `recall index`'s exit status when another index run holds the
// lock (EX_TEMPFAIL: nothing is wrong, try again later).
const exitLocked = 75

func (c *cli) runIndex(args []string) int {
	fs := flag.NewFlagSet("index", flag.ContinueOnError)
	fs.SetOutput(c.stderr)
	fs.Usage = func() {
		fmt.Fprintln(c.stderr, "Usage: recall index [flags]")
		fmt.Fprintln(c.stderr, "Updates searchable text from disk, then fills in pending embeddings. If Ollama is unreachable, text stays searchable and the run exits 0. See --history for pending counts and errors.")
		fmt.Fprintln(c.stderr, "OLLAMA_HOST accepts an HTTP or HTTPS URL, or a bare host with port 11434 by default.")
		fs.PrintDefaults()
	}
	model := fs.String("model", "", "embedding model (default: $RECALL_EMBED_MODEL, else index's current model, else embeddinggemma)")
	embedExec := fs.Bool("embed-exec", false, "embed non-interactive exec sessions too; by default exec sessions are text-indexed only. Later runs with the same model continue until that is done, unless they pass --embed-exec=false")
	history := fs.Bool("history", false, "list recent index runs instead of indexing")
	limit := fs.Int("limit", 20, "with --history: max runs")
	pretty := fs.Bool("pretty", false, "with --history: human-readable table (default output is compact JSON)")
	asJSON := fs.Bool("json", false, "print the run record to stdout even when stdout is a terminal")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() > 0 {
		return c.usageError(fmt.Errorf("unexpected arguments for index: %s", strings.Join(fs.Args(), " ")))
	}
	if *history {
		return c.runIndexHistory(*limit, *pretty)
	}

	// The run record is for machines: printed when stdout is a pipe or file
	// (a script, an agent, a log), not onto a person's terminal, where it would
	// land in the middle of the progress output. --json forces it, for agents
	// whose harness runs commands in a pseudo-terminal.
	emitRecord := *asJSON || !c.stdoutTTY
	execSet := false
	fs.Visit(func(f *flag.Flag) { execSet = execSet || f.Name == "embed-exec" })
	inheritModel := *model == "" && os.Getenv("RECALL_EMBED_MODEL") == ""

	em := embed.New(*model)
	run := store.IndexRun{StartedAt: time.Now().Unix(), Model: em.Model, Host: em.Host(), Interactive: c.stderrTTY}
	start := time.Now()

	// Report a run record even when this process cannot start work.
	unlock, holder, err := lockIndex()
	if err != nil {
		return c.failRun(nil, &run, start, emitRecord, err)
	}
	if unlock == nil {
		run.Status = "locked"
		run.DurationMs = time.Since(start).Milliseconds()
		if path, err := store.DefaultPath(); err == nil {
			store.RecordLockedRun(path, &run, inheritModel, *embedExec)
		}
		c.printIndexRun(&run, emitRecord)
		who := "another `recall index`"
		if holder != "" {
			who += " (pid " + holder + ")"
		}
		fmt.Fprintf(c.stderr, "recall: %s is already running; the index will be current when it finishes\n", who)
		return exitLocked
	}
	defer unlock()

	st, err := tryOpenStore()
	if err != nil {
		return c.failRun(nil, &run, start, emitRecord, err)
	}
	defer st.Close()

	// When neither --model nor RECALL_EMBED_MODEL was set, inherit the index's
	// model so a plain scheduled `recall index` finishes a manual model switch
	// and does not silently undo it.
	if inheritModel {
		if recorded, err := st.NextModel(); err == nil && recorded != "" {
			em = embed.New(recorded)
			run.Model = em.Model
		}
	}
	// They also finish an earlier --embed-exec, unless told not to.
	continuesExec := false
	if !execSet {
		if requested, err := st.ExecRequested(em.Model); err == nil && requested {
			*embedExec, continuesExec = true, true
		}
	}
	if err := st.InterruptAbandonedIndexRuns(); err != nil {
		fmt.Fprintln(c.stderr, "recall: warning: failed to reconcile interrupted index runs: "+err.Error())
	}
	if err := st.RemoveSavedCredentials(); err != nil {
		fmt.Fprintln(c.stderr, "recall: warning: failed to remove credentials from old index runs: "+err.Error())
	}
	if err := st.RepairEmptyEmbeddings(); err != nil {
		return c.failRun(st, &run, start, emitRecord, err)
	}

	// Ctrl-C keeps committed text and embedding batches. A second Ctrl-C kills outright.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	sigDone := make(chan struct{})
	defer close(sigDone)
	go func() {
		select {
		case <-ctx.Done():
			stop()
		case <-sigDone:
		}
	}()

	p := newProgress(c.stderr, c.stderrTTY, em)
	if continuesExec {
		p.Note("also embedding exec sessions, to finish an earlier --embed-exec (pass --embed-exec=false to stop)")
	}
	checkpoint := func(stats index.Stats) *store.IndexRun {
		recordStats(&run, stats)
		run.Status = "running"
		run.DurationMs = time.Since(start).Milliseconds()
		return &run
	}
	stats, err := index.RunWithOptions(ctx, st, em, run.StartedAt, p, checkpoint, index.Options{EmbedExec: *embedExec})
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
	c.finishRun(st, &run, start, emitRecord)
	if sumErr := c.summarize(st, run, em.Model, *embedExec); sumErr != nil && run.Status == "ok" {
		return c.fail(sumErr)
	}

	switch run.Status {
	case "interrupted":
		cmd := "recall index"
		if *embedExec {
			cmd += " --embed-exec"
		}
		fmt.Fprintf(c.stderr, "interrupted: committed text and embeddings are kept; run `%s` again to do the rest\n", cmd)
		return 130
	case "error":
		return c.fail(err)
	default:
		return 0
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

// failRun ends a run that could not start: it reports the error as the run
// record and returns exit code 1.
func (c *cli) failRun(st *store.Store, run *store.IndexRun, start time.Time, emitRecord bool, err error) int {
	run.Status, run.Error = "error", err.Error()
	c.finishRun(st, run, start, emitRecord)
	return c.fail(err)
}

// finishRun stamps the run's duration, records it if st is non-nil
// (best-effort: a failure to log must not change the run's outcome), and,
// when emitRecord is set, prints it to stdout as compact JSON for scripts and
// agents. Progress and the summary go to stderr.
func (c *cli) finishRun(st *store.Store, run *store.IndexRun, start time.Time, emitRecord bool) {
	c.logIndexRun(st, run, start)
	c.printIndexRun(run, emitRecord)
}

func (c *cli) printIndexRun(run *store.IndexRun, emitRecord bool) {
	if emitRecord {
		_ = json.NewEncoder(c.stdout).Encode(run)
	}
}

func (c *cli) logIndexRun(st *store.Store, run *store.IndexRun, start time.Time) {
	run.DurationMs = time.Since(start).Milliseconds()
	if st != nil {
		if err := st.LogIndexRun(run); err != nil {
			fmt.Fprintln(c.stderr, "recall: warning: failed to log index run: "+err.Error())
		}
	}
}

// summarize prints the end-of-run summary to stderr.
func (c *cli) summarize(st *store.Store, run store.IndexRun, model string, includeExec bool) error {
	took := fmtDur(time.Duration(run.DurationMs) * time.Millisecond)
	if run.EmbedMs > 0 {
		took += " (" + fmtDur(time.Duration(run.EmbedMs)*time.Millisecond) + " embedding)"
	}
	// Only the counts that happened; "unchanged" always, as the denominator.
	var parts []string
	for _, cnt := range []struct {
		n    int
		what string
	}{
		{run.New, "new"}, {run.Appended, "appended"}, {run.Changed, "changed"},
		{run.Remodeled, "embedded (unchanged text)"}, {run.Deleted, "deleted"},
	} {
		if cnt.n > 0 {
			parts = append(parts, fmtInt(cnt.n)+" "+cnt.what)
		}
	}
	parts = append(parts, fmtInt(run.Skipped)+" unchanged")
	fmt.Fprintf(c.stderr, "\n%s in %s: %s · %s embedded\n",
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
		fmt.Fprintln(c.stderr, waiting)
	}
	files, chunks, err := st.Counts()
	if err != nil {
		return err
	}
	fmt.Fprintf(c.stderr, "index holds %s sessions, %s chunks\n", fmtInt(files), fmtInt(chunks))
	if mc, err := st.ModelCountsWithOptions(includeExec); err == nil && len(mc) > 1 {
		fmt.Fprintf(c.stderr, "embedding models in index:\n")
		for m, n := range mc {
			fmt.Fprintf(c.stderr, "  %-24s %d files\n", m, n)
		}
		cmd := "recall index"
		if includeExec {
			cmd += " --embed-exec"
		}
		fmt.Fprintf(c.stderr, "re-run `%s` to bring the remaining files onto %s.\n", cmd, model)
	}
	return nil
}

func (c *cli) runIndexHistory(limit int, pretty bool) int {
	st, err := tryOpenStore()
	if err != nil {
		return c.fail(err)
	}
	defer st.Close()
	runs, err := st.RecentIndexRuns(limit)
	if err != nil {
		return c.fail(err)
	}
	if !pretty {
		_ = json.NewEncoder(c.stdout).Encode(runs)
		return 0
	}
	if len(runs) == 0 {
		fmt.Fprintln(c.stderr, "no index runs logged yet")
		return 0
	}
	w := tabwriter.NewWriter(c.stdout, 0, 2, 2, ' ', 0)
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
	return 0
}
