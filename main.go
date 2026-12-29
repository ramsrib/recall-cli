// recall — local-first semantic + full-text search over agent sessions and curated memory.
//
//	recall index                                   reindex changed sessions (all tools)
//	recall "how did I fix pyexpat" [flags]         search
//	recall memory "QUERY" [flags]                  search curated memory notes
//	recall log                                     recent searches
//
// Session-manager commands (list, pin, unpin, resume) live in sessions_cmd.go,
// summary lives in summary_cmd.go, and indexing lives in index_cmd.go.
//
// Search flags: --mode hybrid|semantic|lexical  --source claude|codex|agy|memory
//
//	--project SUBSTR  --since YYYY-MM-DD|7d|24h  --limit N  --model NAME
//	--all  --include-exec  --include-self  --pretty
//	--rerank-host URL  --rerank-model NAME  --rerank-top N  --rerank-fusion pure|rrf
//
// Indexing and search are local: embeddings come from Ollama on OLLAMA_HOST
// (localhost by default). A configured reranker receives the query and top
// session excerpts. A remote Ollama host or reranker receives that content
// over the network. `recall summary` pipes transcript text to `codex exec`.
// See the README's "Privacy & network behavior".
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"text/tabwriter"
	"time"

	"github.com/kballard/go-shellquote"
	"github.com/ramsrib/recall-cli/internal/adapter"
	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/search"
	"github.com/ramsrib/recall-cli/internal/store"
)

// Set at release time via -ldflags "-X main.version=...". Stays "dev" for
// builds made straight from the tree.
var version = "dev"

type cli struct {
	stdout    io.Writer
	stderr    io.Writer
	stdoutTTY bool
	stderrTTY bool
}

func defaultCLI() *cli {
	return &cli{
		stdout:    os.Stdout,
		stderr:    os.Stderr,
		stdoutTTY: isTerminal(os.Stdout),
		stderrTTY: isTerminal(os.Stderr),
	}
}

func main() {
	os.Exit(defaultCLI().run(os.Args[1:]))
}

// run executes one command. Output that could not be written, to a full disk
// for example, fails the command whatever else it did.
func (c *cli) run(args []string) int {
	out := &outputWriter{w: c.stdout}
	c.stdout = out
	code := c.dispatch(args)
	if out.err != nil {
		if failed := c.fail(fmt.Errorf("could not write the output: %w", out.err)); code == 0 {
			return failed
		}
	}
	return code
}

// outputWriter remembers the first failed write, so that commands don't each
// have to check every print, table and JSON encoder.
type outputWriter struct {
	w   io.Writer
	err error
}

func (o *outputWriter) Write(p []byte) (int, error) {
	n, err := o.w.Write(p)
	if err != nil && o.err == nil {
		o.err = err
	}
	return n, err
}

func (c *cli) dispatch(args []string) int {
	if len(args) < 1 {
		c.usage()
		return 2
	}
	// These two cancel their work on a signal and clean up as they return. Any
	// other command may be holding a snapshot, so the rule covers them all.
	if args[0] != "index" && args[0] != "summary" {
		defer removeSnapshotsOnSignal()()
	}
	switch args[0] {
	case "-v", "--version", "version":
		fmt.Fprintln(c.stdout, "recall", version)
		return 0
	case "index":
		return c.runIndex(args[1:])
	case "memory":
		return c.runSearch(args[1:], adapter.SourceMemory)
	case "log":
		return c.runLog(args[1:])
	case "list":
		return c.runList(args[1:])
	case "pin":
		return c.runPin(args[1:], true)
	case "unpin":
		return c.runPin(args[1:], false)
	case "summary":
		return c.runSummary(args[1:])
	case "resume":
		return c.runResume(args[1:])
	case "-h", "--help", "help":
		c.usage()
		return 0
	default:
		return c.runSearch(args, "")
	}
}

// removeSnapshotsOnSignal makes Ctrl-C or SIGTERM delete the temporary copies of
// the Antigravity databases before exiting.
func removeSnapshotsOnSignal() (stop func()) {
	signals, done := make(chan os.Signal, 1), make(chan struct{})
	signal.Notify(signals, os.Interrupt, syscall.SIGTERM)
	go func() {
		select {
		case <-signals:
			adapter.RemoveSnapshots()
			os.Exit(130)
		case <-done:
		}
	}()
	return func() {
		signal.Stop(signals)
		close(done)
	}
}

func (c *cli) usage() {
	fmt.Fprint(c.stderr, `recall — search Claude Code, Codex, and Antigravity session history and curated memory

Usage:
  recall index [--model NAME] [--embed-exec] [--json]
                                update searchable text, then fill in embeddings.
                                Exec sessions get embeddings only with --embed-exec.
                                Text indexing succeeds when Ollama is unreachable.
                                Progress and pending embeddings go to stderr. When
                                stdout isn't a terminal (or with --json), the run record
                                goes there as JSON. Exit 75: another index run is in
                                progress; 130: interrupted (work so far kept)
  recall index --history [--limit N] [--pretty]   recent index runs: timing, counts,
                                pending embeddings, errors, and slowest files
  recall "QUERY" [--mode hybrid|semantic|lexical] [--source claude|codex|agy|memory]
                 [--project SUBSTR] [--since YYYY-MM-DD|7d|24h] [--limit N]
                 [--model NAME] [--include-exec] [--include-self] [--pretty]
                 [--rerank-host URL] [--rerank-model NAME] [--rerank-top N]
                 [--rerank-fusion pure|rrf]
                 Hybrid falls back to lexical if query embedding fails. Search reports
                 stale text or pending embeddings on stderr and filters deleted transcripts.
                 Non-interactive sessions are hidden unless --include-exec. The calling agent
                 session ($CLAUDE_CODE_SESSION_ID, $CODEX_THREAD_ID, or
                 $ANTIGRAVITY_CONVERSATION_ID) is hidden unless --include-self: its own
                 transcript would match its query.
                 Reranking sends the query and up to 25 session excerpts by default.
                 Host and model default to $RECALL_RERANK_HOST and $RECALL_RERANK_MODEL.
                 An empty host disables reranking. A request failure keeps retrieval order.
                 --rerank-fusion pure (default) uses the reranker's order; rrf blends it
                 with the retrieval order, which wins ties.
  recall memory "QUERY"         search curated Claude Code and Codex memory files
  recall "A B C" --all          sessions containing ALL keywords (anywhere)
  recall log [--limit N] [--pretty]            recent searches (every query is logged)

Session manager (also powers the recall-app desktop client):
  recall list [--source S] [--project P] [--since D] [--limit N]
              [--mode interactive|exec|all] [--pretty]
                                one row per session (+ pin/summary state);
                                hides non-interactive exec runs unless --mode
  Search and list use the first user prompt when a session has no saved title.
  recall pin <session-id>       pin a session     (recall unpin <id> to remove)
  recall summary ID [ID...] [--gist] [--refresh] [--cached-only] [--model NAME] [--pretty]
                                one JSON object per ID in argument order. Up to four
                                summaries run at once. --gist omits full summary text.
                                --pretty prints the gist. Newly started sessions work
                                before indexing, as they do with resume.
                                SENDS TRANSCRIPT TEXT to codex exec --ephemeral (network) —
                                needs an installed + authenticated codex CLI.
  recall resume <session-id>    PRINT (never run) the resume command + cwd.
                                For Claude and Codex it prints their bypass flags.

Models:
  index --model NAME embeds only chunks that lack a vector for NAME.
  Search defaults to the index's current model; --model queries another model's vectors.
  Use NAME@DIM to request a dimension from an embedding model that supports it.

Output:
  Default is compact, single-line JSON (incl. transcript path) — agent-first,
  no flag needed when calling from a script or agent.
  Search --pretty prints a table (DATETIME SOURCE SESSION PROJECT TITLE).
`)
}

func (c *cli) runSearch(args []string, lockedSource string) int {
	fs := flag.NewFlagSet("search", flag.ContinueOnError)
	fs.SetOutput(c.stderr)
	mode := fs.String("mode", "hybrid", "hybrid|semantic|lexical (hybrid falls back to lexical if query embedding fails)")
	source := fs.String("source", "", "claude|codex|agy|memory")
	project := fs.String("project", "", "substring match on project path")
	since := fs.String("since", "", "only sessions on/after this date (YYYY-MM-DD, RFC3339, or relative like 7d, 2w, 24h)")
	limit := fs.Int("limit", 20, "max results")
	all := fs.Bool("all", false, "require ALL keywords somewhere in the session (lexical, session-level AND)")
	pretty := fs.Bool("pretty", false, "human-readable table (default output is compact JSON)")
	model := fs.String("model", "", "embedding model for semantic ranking (default: the index's current model)")
	// Usage output prints flag defaults, and this URL can hold credentials, so
	// the environment is read after parsing.
	rerankHost := fs.String("rerank-host", "", "HTTP reranker base URL (default $RECALL_RERANK_HOST; empty disables reranking)")
	rerankModel := fs.String("rerank-model", os.Getenv("RECALL_RERANK_MODEL"), "optional reranker model name")
	rerankTop := fs.Int("rerank-top", search.DefaultRerankTop, "maximum number of session candidates to rerank (at least 1)")
	rerankFusion := fs.String("rerank-fusion", "pure", "pure|rrf (pure uses the reranker's order; rrf blends it with the retrieval order)")
	includeExec := fs.Bool("include-exec", false, "include non-interactive `codex exec`/headless/subagent sessions (hidden by default)")
	includeSelf := fs.Bool("include-self", false, "include the calling agent session ($CLAUDE_CODE_SESSION_ID, $CODEX_THREAD_ID, $ANTIGRAVITY_CONVERSATION_ID; hidden by default)")

	// Allow flags before OR after the query: split positional from flag tokens.
	flagArgs, pos := splitArgs(fs, args)
	if err := fs.Parse(flagArgs); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	rerankHostSet := false
	fs.Visit(func(f *flag.Flag) { rerankHostSet = rerankHostSet || f.Name == "rerank-host" })
	if !rerankHostSet {
		*rerankHost = os.Getenv("RECALL_RERANK_HOST")
	}
	query := strings.TrimSpace(strings.Join(pos, " "))
	if query == "" {
		c.usage()
		return 2
	}
	if lockedSource != "" {
		*source = lockedSource
	}
	if !search.ValidMode(search.Mode(*mode)) {
		return c.usageError(fmt.Errorf("unknown --mode %q (want hybrid, semantic, or lexical)", *mode))
	}
	if *source != "" && !adapter.ValidSearchSource(*source) {
		return c.usageError(fmt.Errorf("unknown --source %q (want claude, codex, agy, or memory)", *source))
	}
	if *rerankTop <= 0 {
		return c.usageError(fmt.Errorf("bad --rerank-top %d (want at least 1; use --rerank-host= to disable reranking)", *rerankTop))
	}
	if *rerankFusion != "pure" && *rerankFusion != "rrf" {
		return c.usageError(fmt.Errorf("bad --rerank-fusion %q (want pure or rrf)", *rerankFusion))
	}
	sinceTs, err := parseSince(*since, time.Now())
	if err != nil {
		return c.usageError(err)
	}

	st, err := tryOpenStore()
	if err != nil {
		return c.fail(err)
	}
	defer st.Close()

	currentModel := searchModel(st)
	c.warnFreshness(st, currentModel, time.Now())
	f := store.Filter{Source: *source, Project: *project, Since: sinceTs, ExcludeExec: !*includeExec}
	if !*includeSelf {
		f.ExcludeSessions = callingSessions()
	}
	var rr search.Reranker = search.Identity{}
	if host := strings.TrimSpace(*rerankHost); host != "" {
		rr = search.HTTPReranker{Host: host, Model: *rerankModel, TopN: *rerankTop}
		if *rerankFusion == "rrf" {
			rr = search.RRFBlendReranker{Inner: rr}
		}
	}
	var results []search.Result
	var rerankErr *search.RerankError
	usedMode, usedModel := *mode, ""
	start := time.Now()
	if *all {
		// session-level AND — pure lexical, no embeddings needed
		usedMode = "all"
		results, err = search.RunAll(st, query, f, *limit)
	} else if *mode == string(search.ModeLexical) {
		results, err = search.Run(st, nil, query, search.ModeLexical, f, *limit, rr)
	} else {
		// Query model: explicit --model, else the index's current model. We
		// embed the query with it and rank only chunks stored under it.
		qmodel := *model
		if qmodel == "" {
			qmodel = currentModel
		}
		if qmodel == "" {
			return c.fail(fmt.Errorf("index is empty — run `recall index` first"))
		}
		em := embed.New(qmodel)
		usedModel = em.Model
		if !f.ExcludeExec && (*mode == string(search.ModeSemantic) || *mode == string(search.ModeHybrid)) {
			c.warnExecEmbeddings(st, em.Model, currentModel, f.Source)
		}
		var otherDims search.OtherDims
		results, otherDims, err = search.RunCountingOtherDims(st, em, query, search.Mode(*mode), f, *limit, rr)
		if otherDims != (search.OtherDims{}) {
			c.warnOtherDims(st, otherDims, em.Model, currentModel)
		}
		var queryErr *search.QueryEmbeddingError
		if *mode == string(search.ModeHybrid) && errors.As(err, &queryErr) {
			fmt.Fprintf(c.stderr, "recall: query embedding failed, falling back to lexical search: %s\n",
				strings.Join(strings.Fields(queryErr.Error()), " "))
			usedMode, usedModel = string(search.ModeLexical), ""
			results, err = search.Run(st, nil, query, search.ModeLexical, f, *limit, rr)
		} else if qmodel != currentModel && (err == nil || errors.As(err, &rerankErr)) {
			c.warnExcluded(st, em.Model)
		}
	}
	if err != nil {
		if !errors.As(err, &rerankErr) {
			return c.fail(err)
		}
		fmt.Fprintf(c.stderr, "recall: reranking failed, using retrieval order: %s\n",
			strings.Join(strings.Fields(rerankErr.Error()), " "))
	}
	c.logSearch(st, query, usedMode, usedModel, f, *limit, results, time.Since(start))

	// Agent-first: default output is compact, single-line JSON (incl. the
	// transcript `path`), so a script/agent gets structured records with no
	// flag. --pretty renders a human table.
	if !*pretty {
		enc := json.NewEncoder(c.stdout) // compact: no indentation, one line
		_ = enc.Encode(results)
		return 0
	}
	if len(results) == 0 {
		fmt.Fprintln(c.stderr, "no matches")
		return 0
	}
	// SESSION is first after date+source: it's the value you copy to resume a session.
	w := tabwriter.NewWriter(c.stdout, 0, 2, 2, ' ', 0)
	fmt.Fprintln(w, "DATETIME\tSOURCE\tSESSION\tPROJECT\tTITLE")
	for _, r := range results {
		when := "—"
		if r.Ts > 0 {
			when = time.Unix(r.Ts, 0).Format("2006-01-02 15:04") // local, minute resolution
		}
		fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\n",
			when, r.Source, r.SessionID,
			truncate(filepath.Base(r.Project), 24), truncate(r.Title, 80))
	}
	_ = w.Flush()
	return 0
}

// searchModel is the model a search uses by default: the index's current one.
// Before any vector is saved, it is the one the next index run would use, so that
// searches still report pending chunks and hybrid falls back to keywords. It is
// empty if nothing was ever indexed.
func searchModel(st *store.Store) string {
	if model, err := st.CurrentModel(); err == nil && model != "" {
		return model
	}
	if model, err := st.NextModel(); err == nil && model != "" {
		return model
	}
	if _, chunks, err := st.Counts(); err == nil && chunks > 0 {
		return embed.DefaultModel
	}
	return ""
}

// logSearch records the search in the query log (best-effort, non-optional).
// A logging failure only warns — it never affects the search the user just ran.
func (c *cli) logSearch(st *store.Store, query, mode, model string, f store.Filter, limit int, results []search.Result, dur time.Duration) {
	top := make([]string, 0, 10)
	for _, r := range results {
		if len(top) >= 10 {
			break
		}
		top = append(top, r.Source+"/"+r.SessionID)
	}
	err := st.LogQuery(store.QueryLog{
		Ts: time.Now().Unix(), Query: query, Mode: mode,
		Source: f.Source, Project: f.Project, Since: f.Since, Limit: limit,
		Model: model, NResults: len(results), TopSessions: top,
		DurationMs: dur.Milliseconds(),
	})
	if err != nil {
		fmt.Fprintln(c.stderr, "recall: warning: failed to log query: "+err.Error())
	}
}

// runLog prints recently logged searches (newest first).
func (c *cli) runLog(args []string) int {
	fs := flag.NewFlagSet("log", flag.ContinueOnError)
	fs.SetOutput(c.stderr)
	limit := fs.Int("limit", 20, "max entries")
	pretty := fs.Bool("pretty", false, "human-readable table (default output is compact JSON)")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() > 0 {
		return c.usageError(fmt.Errorf("unexpected arguments for log: %s", strings.Join(fs.Args(), " ")))
	}

	st, err := tryOpenStore()
	if err != nil {
		return c.fail(err)
	}
	defer st.Close()
	qs, err := st.RecentQueries(*limit)
	if err != nil {
		return c.fail(err)
	}

	if !*pretty {
		_ = json.NewEncoder(c.stdout).Encode(qs)
		return 0
	}
	if len(qs) == 0 {
		fmt.Fprintln(c.stderr, "no queries logged yet")
		return 0
	}
	w := tabwriter.NewWriter(c.stdout, 0, 2, 2, ' ', 0)
	fmt.Fprintln(w, "DATETIME\tMODE\tMODEL\tN\tms\tQUERY")
	for _, q := range qs {
		when := time.Unix(q.Ts, 0).Format("2006-01-02 15:04")
		fmt.Fprintf(w, "%s\t%s\t%s\t%d\t%d\t%s\n",
			when, q.Mode, truncate(q.Model, 20), q.NResults, q.DurationMs, truncate(q.Query, 50))
	}
	_ = w.Flush()
	return 0
}

func (c *cli) warnFreshness(st *store.Store, model string, now time.Time) {
	if ts, err := st.LastTextUpdate(); err == nil && ts > 0 {
		if age := now.Sub(time.Unix(ts, 0)); age > 2*time.Hour {
			fmt.Fprintf(c.stderr, "recall: index last updated %dh ago; newer sessions are missing (run: recall index)\n", int(age/time.Hour))
		}
	}
	if model != "" {
		if pending, err := st.PendingChunks(model); err == nil && pending > 0 {
			fmt.Fprintf(c.stderr, "recall: %s not yet embedded; newest sessions match by keyword only\n", plural(pending, "chunk"))
		}
	}
}

// warnExcluded reports incomplete vectors when searching a non-default model.
func (c *cli) warnExcluded(st *store.Store, model string) {
	n, err := st.FilesNotOnModel(model)
	if err != nil || n == 0 {
		return
	}
	fmt.Fprintf(c.stderr,
		"recall: %s lack a complete set of vectors for %s (run: recall index --model %s)\n",
		plural(n, "session"), model, model)
}

// warnOtherDims reports vectors the search had to skip because the model now
// returns another size, and leaves a note for the next index run to replace them.
func (c *cli) warnOtherDims(st *store.Store, skipped search.OtherDims, model, currentModel string) {
	if err := st.ReportOtherDims(model, skipped.Interactive > 0, skipped.Exec > 0); err != nil {
		fmt.Fprintln(c.stderr, "recall: warning: failed to report a changed vector size to the index: "+err.Error())
	}
	cmd := "recall index"
	if skipped.Exec > 0 {
		cmd += " --embed-exec"
	}
	if model != currentModel {
		cmd += " " + shellquote.Join("--model", model)
	}
	fmt.Fprintf(c.stderr, "recall: %s matched by keyword only, because %s now returns vectors of another size (run: %s)\n",
		plural(skipped.Interactive+skipped.Exec, "chunk"), model, cmd)
}

func (c *cli) warnExecEmbeddings(st *store.Store, model, currentModel, source string) {
	files, err := st.PendingExecFiles(model)
	if err != nil {
		return
	}
	exists := adapter.TranscriptChecker()
	for _, f := range files {
		if (source == "" || f.Source == source) && exists(f.Path, f.Source) {
			cmd := "recall index --embed-exec"
			if model != currentModel {
				cmd += " " + shellquote.Join("--model", model)
			}
			fmt.Fprintf(c.stderr, "recall: some exec transcript chunks still need embeddings (run: %s)\n", cmd)
			return
		}
	}
}

func (c *cli) usageError(err error) int {
	fmt.Fprintln(c.stderr, "recall: "+err.Error())
	return 2
}

func (c *cli) fail(err error) int {
	fmt.Fprintln(c.stderr, "recall: "+err.Error())
	return 1
}

// --- helpers ----------------------------------------------------------------

// splitArgs separates flag tokens (and their values) from positional words
// using fs's own registered flags, so flags may appear before or after
// positional arguments and "--" stops flag parsing.
func splitArgs(fs *flag.FlagSet, args []string) (flags, pos []string) {
	isBool := map[string]bool{"h": true, "help": true}
	isValue := map[string]bool{}
	fs.VisitAll(func(f *flag.Flag) {
		if bf, ok := f.Value.(interface{ IsBoolFlag() bool }); ok && bf.IsBoolFlag() {
			isBool[f.Name] = true
		} else {
			isValue[f.Name] = true
		}
	})
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			name := strings.TrimLeft(a, "-")
			if strings.Contains(name, "=") {
				flags = append(flags, a)
				continue
			}
			flags = append(flags, a)
			if isValue[name] && !isBool[name] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
			continue
		}
		pos = append(pos, a)
	}
	return flags, pos
}

func callingSessions() []store.SessionRef {
	var refs []store.SessionRef
	for _, e := range []struct{ source, env string }{
		{adapter.SourceClaude, "CLAUDE_CODE_SESSION_ID"},
		{adapter.SourceCodex, "CODEX_THREAD_ID"},
		{adapter.SourceAgy, "ANTIGRAVITY_CONVERSATION_ID"},
	} {
		if id := strings.TrimSpace(os.Getenv(e.env)); id != "" {
			refs = append(refs, store.SessionRef{Source: e.source, SessionID: id})
		}
	}
	return refs
}

// tryOpenStore opens the default index DB, returning the error instead of exiting.
func tryOpenStore() (*store.Store, error) {
	path, err := store.DefaultPath()
	if err != nil {
		return nil, err
	}
	return store.Open(path)
}

// parseSince parses YYYY-MM-DD (local midnight), RFC3339, or relative offsets
// like 7d, 2w, 24h, 30m into a unix timestamp in seconds.
func parseSince(s string, now time.Time) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, nil
	}
	if t, err := time.ParseInLocation("2006-01-02", s, now.Location()); err == nil {
		return t.Unix(), nil
	}
	if t, err := time.Parse(time.RFC3339, s); err == nil {
		return t.Unix(), nil
	}
	if unit := s[len(s)-1]; (unit == 'd' || unit == 'w') && len(s) > 1 {
		if n, err := strconv.Atoi(s[:len(s)-1]); err == nil && n > 0 {
			days := n
			if unit == 'w' {
				days *= 7
			}
			return now.Add(-time.Duration(days) * 24 * time.Hour).Unix(), nil
		}
	}
	if d, err := time.ParseDuration(s); err == nil && d > 0 {
		return now.Add(-d).Unix(), nil
	}
	return 0, fmt.Errorf("bad --since %q (want YYYY-MM-DD, RFC3339, or relative like 7d, 2w, 24h)", s)
}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) > n {
		return string(r[:n-1]) + "…"
	}
	return s
}
