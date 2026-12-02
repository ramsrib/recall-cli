// recall — local-first semantic + full-text search over Claude Code and Codex sessions.
//
//	recall index                                   reindex changed sessions (both tools)
//	recall "how did I fix pyexpat" [flags]         search
//	recall log                                     recent searches
//
// Session-manager commands (list, pin, unpin, summary, resume) live in sessions_cmd.go.
//
// Search flags: --mode hybrid|semantic|lexical  --source claude|codex|agy
//
//	--project SUBSTR  --since YYYY-MM-DD  --limit N  --model NAME
//	--all  --include-exec  --pretty
//
// Indexing and search are local: embeddings come from Ollama on OLLAMA_HOST
// (localhost by default). The two ways content leaves the machine are `recall
// summary`, which pipes transcript text to `codex exec`, and a non-local
// OLLAMA_HOST. See the README's "Privacy & network behavior".
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/search"
	"github.com/ramsrib/recall-cli/internal/store"
)

// Set at release time via -ldflags "-X main.version=...". Stays "dev" for
// builds made straight from the tree.
var version = "dev"

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "-v", "--version", "version":
		fmt.Println("recall", version)
	case "index":
		runIndex(os.Args[2:])
	case "log":
		runLog(os.Args[2:])
	case "list":
		runList(os.Args[2:])
	case "pin":
		runPin(os.Args[2:], true)
	case "unpin":
		runPin(os.Args[2:], false)
	case "summary":
		runSummary(os.Args[2:])
	case "resume":
		runResume(os.Args[2:])
	case "-h", "--help", "help":
		usage()
	default:
		runSearch(os.Args[1:])
	}
}

func usage() {
	fmt.Fprint(os.Stderr, `recall — search Claude Code, Codex, and Antigravity session history

Usage:
  recall index [--model NAME] [--json]
                                update searchable text, then fill in embeddings.
                                Text indexing succeeds when Ollama is unreachable.
                                Progress and pending embeddings go to stderr. When
                                stdout isn't a terminal (or with --json), the run record
                                goes there as JSON. Exit 75: another index run is in
                                progress; 130: interrupted (work so far kept)
  recall index --history [--limit N] [--pretty]   recent index runs: timing, counts,
                                pending embeddings, errors, and slowest files
  recall "QUERY" [--mode hybrid|semantic|lexical] [--source claude|codex|agy]
                 [--project SUBSTR] [--since YYYY-MM-DD] [--limit N]
                 [--model NAME] [--include-exec] [--include-self] [--pretty]
                 Hybrid falls back to lexical if query embedding fails. Search reports
                 stale text or pending embeddings on stderr and filters deleted transcripts.
                 Non-interactive sessions are hidden unless --include-exec. The Claude Code
                 session running the search ($CLAUDE_CODE_SESSION_ID) is hidden unless
                 --include-self: its own transcript would match its query.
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
                                the only command that leaves the machine. Needs an
                                installed + authenticated codex CLI.
  recall resume <session-id>    PRINT (never run) the resume command + cwd.
                                For Claude and Codex it prints their bypass flags.

Models:
  index --model NAME embeds only chunks that lack a vector for NAME.
  Search defaults to the index's current model; --model queries another model's vectors.

Output:
  Default is compact, single-line JSON (incl. transcript path) — agent-first,
  no flag needed when calling from a script or agent.
  Search --pretty prints a table (DATETIME SOURCE SESSION PROJECT TITLE).
`)
}

func runSearch(args []string) {
	fs := flag.NewFlagSet("search", flag.ExitOnError)
	mode := fs.String("mode", "hybrid", "hybrid|semantic|lexical (hybrid falls back to lexical if query embedding fails)")
	source := fs.String("source", "", "claude|codex|agy")
	project := fs.String("project", "", "substring match on project path")
	since := fs.String("since", "", "only sessions on/after this date (YYYY-MM-DD)")
	limit := fs.Int("limit", 20, "max results")
	all := fs.Bool("all", false, "require ALL keywords somewhere in the session (lexical, session-level AND)")
	pretty := fs.Bool("pretty", false, "human-readable table (default output is compact JSON)")
	model := fs.String("model", "", "embedding model for semantic ranking (default: the index's current model)")
	includeExec := fs.Bool("include-exec", false, "include non-interactive `codex exec`/headless sessions (hidden by default)")
	includeSelf := fs.Bool("include-self", false, "include the Claude Code session running this search ($CLAUDE_CODE_SESSION_ID; hidden by default)")

	// Allow flags before OR after the query: split positional from flag tokens.
	flagArgs, pos := splitArgs(args)
	_ = fs.Parse(flagArgs)
	query := strings.TrimSpace(strings.Join(pos, " "))
	if query == "" {
		usage()
		os.Exit(2)
	}

	st := openStore()
	defer st.Close()

	currentModel, _ := st.GetMeta("embed_model")
	warnFreshness(st, currentModel, time.Now())
	f := store.Filter{Source: *source, Project: *project, Since: parseSince(*since), ExcludeExec: !*includeExec}
	if !*includeSelf {
		f.ExcludeClaudeSessionID = os.Getenv("CLAUDE_CODE_SESSION_ID")
	}
	var results []search.Result
	var err error
	usedMode, usedModel := *mode, ""
	start := time.Now()
	if *all {
		// session-level AND — pure lexical, no embeddings needed
		usedMode = "all"
		results, err = search.RunAll(st, query, f, *limit)
	} else if *mode == string(search.ModeLexical) {
		results, err = search.Run(st, nil, query, search.ModeLexical, f, *limit, nil)
	} else {
		// Query model: explicit --model, else the index's current model. We
		// embed the query with it and rank only chunks stored under it.
		qmodel := *model
		if qmodel == "" {
			qmodel = currentModel
		}
		if qmodel == "" {
			fatal(fmt.Errorf("index is empty — run `recall index` first"))
		}
		em := embed.New(qmodel)
		usedModel = em.Model
		results, err = search.Run(st, em, query, search.Mode(*mode), f, *limit, nil)
		var queryErr *search.QueryEmbeddingError
		if *mode == string(search.ModeHybrid) && errors.As(err, &queryErr) {
			fmt.Fprintf(os.Stderr, "recall: query embedding failed, falling back to lexical search: %s\n",
				strings.Join(strings.Fields(queryErr.Error()), " "))
			usedMode, usedModel = string(search.ModeLexical), ""
			results, err = search.Run(st, nil, query, search.ModeLexical, f, *limit, nil)
		} else if err == nil && qmodel != currentModel {
			warnExcluded(st, em.Model)
		}
	}
	if err != nil {
		fatal(err)
	}
	logSearch(st, query, usedMode, usedModel, f, *limit, results, time.Since(start))

	// Agent-first: default output is compact, single-line JSON (incl. the
	// transcript `path`), so a script/agent gets structured records with no
	// flag. --pretty renders a human table.
	if !*pretty {
		enc := json.NewEncoder(os.Stdout) // compact: no indentation, one line
		_ = enc.Encode(results)
		return
	}
	if len(results) == 0 {
		fmt.Fprintln(os.Stderr, "no matches")
		return
	}
	// SESSION is first after date+source: it's the value you copy to resume a session.
	w := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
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
}

// logSearch records the search in the query log (best-effort, non-optional).
// A logging failure only warns — it never affects the search the user just ran.
func logSearch(st *store.Store, query, mode, model string, f store.Filter, limit int, results []search.Result, dur time.Duration) {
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
		fmt.Fprintln(os.Stderr, "recall: warning: failed to log query: "+err.Error())
	}
}

// runLog prints recently logged searches (newest first).
func runLog(args []string) {
	fs := flag.NewFlagSet("log", flag.ExitOnError)
	limit := fs.Int("limit", 20, "max entries")
	pretty := fs.Bool("pretty", false, "human-readable table (default output is compact JSON)")
	_ = fs.Parse(args)

	st := openStore()
	defer st.Close()
	qs, err := st.RecentQueries(*limit)
	if err != nil {
		fatal(err)
	}

	if !*pretty {
		_ = json.NewEncoder(os.Stdout).Encode(qs)
		return
	}
	if len(qs) == 0 {
		fmt.Fprintln(os.Stderr, "no queries logged yet")
		return
	}
	w := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
	fmt.Fprintln(w, "DATETIME\tMODE\tMODEL\tN\tms\tQUERY")
	for _, q := range qs {
		when := time.Unix(q.Ts, 0).Format("2006-01-02 15:04")
		fmt.Fprintf(w, "%s\t%s\t%s\t%d\t%d\t%s\n",
			when, q.Mode, truncate(q.Model, 20), q.NResults, q.DurationMs, truncate(q.Query, 50))
	}
	_ = w.Flush()
}

func warnFreshness(st *store.Store, model string, now time.Time) {
	if ts, err := st.LastTextUpdate(); err == nil && ts > 0 {
		if age := now.Sub(time.Unix(ts, 0)); age > 2*time.Hour {
			fmt.Fprintf(os.Stderr, "recall: index last updated %dh ago; newer sessions are missing (run: recall index)\n", int(age/time.Hour))
		}
	}
	if model != "" {
		if pending, err := st.PendingChunks(model); err == nil && pending > 0 {
			fmt.Fprintf(os.Stderr, "recall: %s not yet embedded; newest sessions match by keyword only\n", plural(pending, "chunk"))
		}
	}
}

// warnExcluded reports incomplete vectors when searching a non-default model.
func warnExcluded(st *store.Store, model string) {
	n, err := st.FilesNotOnModel(model)
	if err != nil || n == 0 {
		return
	}
	fmt.Fprintf(os.Stderr,
		"recall: %s lack a complete set of vectors for %s (run: recall index --model %s)\n",
		plural(n, "session"), model, model)
}

// --- helpers ----------------------------------------------------------------

// splitArgs separates flag tokens (and their values) from positional query words,
// so flags may appear before or after the query.
func splitArgs(args []string) (flags, pos []string) {
	boolFlags := map[string]bool{
		"--pretty": true, "-pretty": true, "--all": true, "-all": true,
		"--refresh": true, "-refresh": true,
		"--include-exec": true, "-include-exec": true,
		"--include-self": true, "-include-self": true,
		"--cached-only": true, "-cached-only": true,
		"--gist": true, "-gist": true,
	}
	for i := 0; i < len(args); i++ {
		a := args[i]
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			if !boolFlags[a] && !strings.Contains(a, "=") && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
			continue
		}
		pos = append(pos, a)
	}
	return
}

func openStore() *store.Store {
	path, err := store.DefaultPath()
	if err != nil {
		fatal(err)
	}
	st, err := store.Open(path)
	if err != nil {
		fatal(err)
	}
	return st
}

func mustCounts(st *store.Store) (int, int) {
	f, c, err := st.Counts()
	if err != nil {
		fatal(err)
	}
	return f, c
}

func parseSince(s string) int64 {
	if s == "" {
		return 0
	}
	t, err := time.Parse("2006-01-02", s)
	if err != nil {
		fatal(fmt.Errorf("bad --since %q (want YYYY-MM-DD)", s))
	}
	return t.Unix()
}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) > n {
		return string(r[:n-1]) + "…"
	}
	return s
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "recall: "+err.Error())
	os.Exit(1)
}
