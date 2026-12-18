// Session-management commands. They round out the CLI on their own, and they are
// also the API that the recall-app desktop client is built on
// (https://github.com/ramsrib/recall-app):
//
//	recall list                 one row per session (+ pin/summary state)
//	recall pin / unpin <id>     manage pinned sessions
//	recall summary <id>         concise per-session overview (via codex), cached
//	recall resume <id>          emit the resume command + cwd for a session
//
// Two of these reach outside the process, and both are deliberate:
//
//   - `summary` pipes transcript text into `codex exec` (network-backed). It is the
//     only command in recall that sends conversation content off the machine.
//   - `resume` PRINTS a resume command that carries --dangerously-skip-permissions
//     (Claude) or --dangerously-bypass-approvals-and-sandbox (Codex). It never
//     executes it; running it is the caller's explicit choice.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"text/tabwriter"
	"time"

	"github.com/kballard/go-shellquote"
	"github.com/ramsrib/recall-cli/internal/adapter"
	"github.com/ramsrib/recall-cli/internal/index"
	"github.com/ramsrib/recall-cli/internal/store"
)

// --- recall list ------------------------------------------------------------

func runList(args []string) {
	fs := flag.NewFlagSet("list", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "Usage: recall list [flags]")
		fmt.Fprintln(os.Stderr, "Lists sessions from disk, using the first user prompt when a session has no saved title.")
		fs.PrintDefaults()
	}
	source := fs.String("source", "", "claude|codex|agy")
	project := fs.String("project", "", "substring match on project path")
	since := fs.String("since", "", "only sessions on/after this date (YYYY-MM-DD, RFC3339, or relative like 7d, 2w, 24h)")
	limit := fs.Int("limit", 0, "max sessions (0 = all)")
	mode := fs.String("mode", "interactive",
		"`MODE` selects interactive, exec, or all. Default hides non-interactive and headless runs.")
	pretty := fs.Bool("pretty", false, "human-readable table (default: compact JSON)")
	_ = fs.Parse(args)
	if fs.NArg() > 0 {
		usageErr(fmt.Errorf("unexpected arguments for list: %s", strings.Join(fs.Args(), " ")))
	}
	if *source != "" && !adapter.ValidSource(*source) {
		usageErr(fmt.Errorf("unknown --source %q (want claude, codex, or agy)", *source))
	}
	switch *mode {
	case "interactive", "exec", "all":
	default:
		usageErr(fmt.Errorf("unknown --mode %q (want interactive, exec, or all)", *mode))
	}
	sinceTs, err := parseSince(*since, time.Now())
	if err != nil {
		usageErr(err)
	}

	st := openStore()
	defer st.Close()

	// Reconcile the sessions registry with disk so new sessions show up without a
	// reindex. Cheap: unchanged files cost only a stat (open-only-changed).
	if err := index.RefreshSessions(context.Background(), st); err != nil {
		fmt.Fprintln(os.Stderr, "recall: warning: session refresh failed: "+err.Error())
	}

	f := store.Filter{Source: *source, Project: *project, Since: sinceTs}
	all, err := st.ListSessions(f)
	if err != nil {
		fatal(err)
	}
	// Keep only the requested modes (mode is a stored column, no file reads).
	sessions := make([]store.SessionMeta, 0, len(all))
	for _, s := range all {
		switch *mode {
		case "all":
		case "exec":
			if s.Mode != "exec" {
				continue
			}
		default: // "interactive"
			if s.Mode == "exec" {
				continue
			}
		}
		sessions = append(sessions, s)
	}
	if *limit > 0 && len(sessions) > *limit {
		sessions = sessions[:*limit]
	}

	if !*pretty {
		_ = json.NewEncoder(os.Stdout).Encode(sessions)
		return
	}
	if len(sessions) == 0 {
		fmt.Fprintln(os.Stderr, "no sessions found")
		return
	}
	w := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
	fmt.Fprintln(w, "DATETIME\tSOURCE\tSESSION\tPROJECT\tTITLE\tFLAGS")
	for _, s := range sessions {
		when := "—"
		if s.LastTs > 0 {
			when = time.Unix(s.LastTs, 0).Format("2006-01-02 15:04")
		}
		flags := ""
		if s.Pinned {
			flags += "📌"
		}
		if s.HasSummary {
			flags += "✶"
		}
		if s.Mode == "exec" {
			flags += "⚙"
		}
		fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%s\n",
			when, s.Source, s.SessionID,
			truncate(filepath.Base(s.Project), 22), truncate(s.Title, 80), flags)
	}
	_ = w.Flush()
}

// --- recall pin / unpin -----------------------------------------------------

type pinResponse struct {
	Pinned    bool   `json:"pinned"`
	SessionID string `json:"session_id"`
	Source    string `json:"source"`
}

func runPin(args []string, pin bool) {
	name := "pin"
	if !pin {
		name = "unpin"
	}
	fs := flag.NewFlagSet(name, flag.ExitOnError)
	source := fs.String("source", "", "claude|codex|agy (auto-detected if omitted)")
	flagArgs, pos := splitArgs(fs, args)
	_ = fs.Parse(flagArgs)
	if len(pos) < 1 {
		usageErr(fmt.Errorf("usage: recall %s <session-id> [--source claude|codex|agy]", name))
	}
	if *source != "" && !adapter.ValidSource(*source) {
		usageErr(fmt.Errorf("unknown --source %q (want claude, codex, or agy)", *source))
	}
	id := pos[0]

	st := openStore()
	defer st.Close()

	src := *source
	if src == "" {
		if !pin {
			// Check the pins table directly so unpin still works after a
			// deleted transcript has been pruned from the sessions registry.
			if s, ok, err := st.PinnedSourceByID(id); err != nil {
				fatal(err)
			} else if ok {
				src = s
			}
		}
		if src == "" {
			loc, err := sessionLookup(st)(id)
			if err != nil {
				fatal(err)
			}
			src = loc.source
		}
	}
	var err error
	if pin {
		err = st.Pin(src, id, time.Now().Unix())
	} else {
		err = st.Unpin(src, id)
	}
	if err != nil {
		fatal(err)
	}
	_ = json.NewEncoder(os.Stdout).Encode(pinResponse{
		Pinned: pin, SessionID: id, Source: src,
	})
}

// --- recall resume ----------------------------------------------------------

type resumeResponse struct {
	Command   string `json:"command"`
	Cwd       string `json:"cwd"`
	Path      string `json:"path"`
	SessionID string `json:"session_id"`
	Source    string `json:"source"`
}

func runResume(args []string) {
	fs := flag.NewFlagSet("resume", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "Usage: recall resume ID")
		fmt.Fprintln(os.Stderr, "Prints the resume command and working directory. Finds sessions on disk before they are indexed.")
	}
	flagArgs, pos := splitArgs(fs, args)
	_ = fs.Parse(flagArgs)
	if len(pos) < 1 {
		usageErr(fmt.Errorf("usage: recall resume <session-id>"))
	}
	id := pos[0]

	st := openStore()
	defer st.Close()
	session, err := sessionLookup(st)(id)
	if err != nil {
		fatal(err)
	}
	cwd := session.project
	if cwd == "" {
		cwd, _ = os.UserHomeDir()
	}
	_ = json.NewEncoder(os.Stdout).Encode(resumeResponse{
		Command:   resumeCommand(session.source, id, cwd),
		Cwd:       cwd,
		Path:      session.path,
		SessionID: id,
		Source:    session.source,
	})
}

type sessionLocation struct{ source, project, path string }

// sessionLookup refreshes the registry at most once for all IDs in a command.
func sessionLookup(st *store.Store) func(string) (sessionLocation, error) {
	refresh := sync.OnceValue(func() error { return index.RefreshSessions(context.Background(), st) })
	exists := adapter.TranscriptChecker()
	return func(id string) (sessionLocation, error) {
		src, project, path, ok, err := st.SessionByID(id)
		if err != nil {
			return sessionLocation{}, err
		}
		if !ok || !exists(path, src) {
			if err := refresh(); err != nil {
				return sessionLocation{}, err
			}
			src, project, path, ok, err = st.SessionByID(id)
			if err != nil {
				return sessionLocation{}, err
			}
			if !ok || !exists(path, src) {
				return sessionLocation{}, fmt.Errorf("session %q not found", id)
			}
		}
		return sessionLocation{src, project, path}, nil
	}
}

func resumeCommand(source, id, cwd string) string {
	switch source {
	case adapter.SourceAgy:
		return shellquote.Join("cd", cwd) + " && " + shellquote.Join("agy", "--conversation", id)
	case adapter.SourceCodex:
		return "codex --dangerously-bypass-approvals-and-sandbox resume " + id
	default: // claude
		return "claude --dangerously-skip-permissions --resume " + id
	}
}

// --- recall summary ---------------------------------------------------------

const summaryPrompt = `You are summarizing a coding-session transcript provided on stdin.
Goal: let me (a) recognize whether this is the session I want and (b) recall what was found/decided and what's left to do — WITHOUT re-reading it. Favor concrete outcomes, decisions, and findings over a table of contents.

Output PLAIN TEXT in exactly this shape (no markdown, no preamble, keep the labels):

Gist: <one sentence — the bottom line of the session>
Key points:
- <a concrete finding, decision, answer, or change — a full clause with specifics (the root cause, the number, the choice made, the file/service); NOT a topic heading>
- <3 to 6 bullets; fold in artifacts produced — docs, PRs, tasks, key files/commands>
Outcome: <where it ended — solved / shipped / blocked / self-resolved — and the bottom-line state>
Next: <unresolved items, pending decisions, or follow-ups, with any deadline; write a single — if nothing is left to do>

Rules: prefer concrete nouns (file paths, IDs, services, numbers) over vague phrasing; each Key point must say what was learned or done, not merely the subject. Be terse. Do NOT run any commands or tools — just read and summarize.`

func runSummary(args []string) {
	fs := flag.NewFlagSet("summary", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "Usage: recall summary ID [ID...] [flags]")
		fmt.Fprintln(os.Stderr, "Prints one compact JSON object per ID in order. Runs up to four generations via codex exec --ephemeral at once. Finds sessions before they are indexed.")
		fs.PrintDefaults()
	}
	model := fs.String("model", "", "codex model to use (default: codex's configured model)")
	refresh := fs.Bool("refresh", false, "ignore cache and regenerate")
	cachedOnly := fs.Bool("cached-only", false,
		"read the cache without requiring the transcript on a hit. Return an empty summary for a known session with no cache.")
	gistOnly := fs.Bool("gist", false, "omit full summary text from JSON output")
	pretty := fs.Bool("pretty", false, "print the gist for each session")
	flagArgs, ids := splitArgs(fs, args)
	_ = fs.Parse(flagArgs)
	if len(ids) == 0 {
		fs.Usage()
		os.Exit(2)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	st := openStore()
	defer st.Close()
	lookup := sessionLookup(st)
	results := make(map[string]*summaryResult, len(ids))
	jobs := make(chan *summaryResult, len(ids))
	for _, id := range ids {
		if _, already := results[id]; already {
			continue
		}
		result := &summaryResult{id: id}
		results[id] = result
		if *cachedOnly {
			result.location.source, result.text, result.cached, result.err = st.CachedSummaryByID(id)
			if result.cached || result.err != nil {
				continue
			}
		}
		result.location, result.err = lookup(id)
		if result.err == nil && !*cachedOnly {
			jobs <- result
		}
	}
	close(jobs)

	var workers sync.WaitGroup
	for range min(4, len(jobs)) {
		workers.Go(func() {
			for r := range jobs {
				r.text, r.cached, r.err = summarizeSession(ctx, st, r.location, r.id, *model, *refresh)
			}
		})
	}
	workers.Wait()

	failed := false
	enc := json.NewEncoder(os.Stdout)
	for _, id := range ids {
		r := results[id]
		failed = failed || r.err != nil
		r.emit(enc, *gistOnly, *pretty, len(ids) > 1)
	}
	if ctx.Err() != nil {
		st.Close()
		os.Exit(130)
	}
	if failed {
		st.Close()
		os.Exit(1)
	}
}

type summaryResult struct {
	id       string
	location sessionLocation
	text     string
	cached   bool
	err      error
}

type summaryResponse struct {
	Cached    bool    `json:"cached"`
	Gist      string  `json:"gist"`
	SessionID string  `json:"session_id"`
	Source    string  `json:"source"`
	Summary   *string `json:"summary,omitempty"`
}

type summaryErrorResponse struct {
	SessionID string `json:"session_id"`
	Error     string `json:"error"`
}

const defaultSummaryTimeout = 3 * time.Minute

func summaryTimeout() time.Duration {
	if s := strings.TrimSpace(os.Getenv("RECALL_SUMMARY_TIMEOUT")); s != "" {
		if d, err := time.ParseDuration(s); err == nil && d > 0 {
			return d
		}
	}
	return defaultSummaryTimeout
}

func summarizeSession(ctx context.Context, st *store.Store, location sessionLocation, id, model string, refresh bool) (string, bool, error) {
	src, path := location.source, location.path

	input, cached, mtime, err := summaryInput(st, src, id, path, model, refresh)
	if err != nil || cached {
		return input, cached, err
	}
	if strings.TrimSpace(input) == "" {
		return "", false, fmt.Errorf("no readable transcript at %s", path)
	}
	fmt.Fprintf(os.Stderr, "summarizing %s via codex…\n", id)
	summary, err := codexSummarize(ctx, input, model)
	if err != nil {
		return "", false, err
	}
	if err := st.SetSummary(src, id, mtime, model, summary, time.Now().Unix()); err != nil {
		fmt.Fprintln(os.Stderr, "recall: warning: failed to cache summary: "+err.Error())
	}
	return summary, false, nil
}

func summaryInput(st *store.Store, source, id, path, model string, refresh bool) (string, bool, int64, error) {
	sf, closeSession, err := adapter.OpenSession(path, source)
	if err != nil {
		return "", false, 0, err
	}
	defer closeSession()
	mtime, _, _, err := sf.Stamp()
	if err != nil {
		return "", false, 0, err
	}
	if !refresh {
		if cached, hit, err := st.GetSummary(source, id, mtime, model); err == nil && hit {
			return cached, true, mtime, nil
		}
	}
	recs, err := adapter.Parse(sf)
	if err != nil {
		return "", false, 0, err
	}
	return buildTranscriptText(recs), false, mtime, nil
}

func (r *summaryResult) emit(enc *json.Encoder, gistOnly, pretty, multiple bool) {
	if r.err != nil {
		if pretty {
			fmt.Fprintf(os.Stdout, "%s\t%s\n", r.id, r.err)
		} else {
			_ = enc.Encode(summaryErrorResponse{SessionID: r.id, Error: r.err.Error()})
		}
		return
	}
	gist := summaryGist(r.text)
	if pretty {
		if multiple {
			fmt.Printf("%s\t%s\n", r.id, gist)
		} else {
			fmt.Println(gist)
		}
		return
	}
	out := summaryResponse{
		Cached:    r.cached,
		Gist:      gist,
		SessionID: r.id,
		Source:    r.location.source,
	}
	if !gistOnly {
		text := r.text
		out.Summary = &text
	}
	_ = enc.Encode(out)
}

func summaryGist(summary string) string {
	for line := range strings.SplitSeq(summary, "\n") {
		if gist, ok := strings.CutPrefix(strings.TrimSpace(line), "Gist:"); ok {
			return strings.TrimSpace(gist)
		}
	}
	return ""
}

// buildTranscriptText renders a session's messages into a plain-text conversation
// for the summarizer, capped (keeping head + tail) so long sessions stay within
// the model's context — the start and end matter most for a glance summary.
func buildTranscriptText(recs []adapter.Record) string {
	var b strings.Builder
	for _, r := range recs {
		b.WriteString(strings.ToUpper(r.Role))
		b.WriteString(":\n")
		b.WriteString(r.Text)
		b.WriteString("\n\n")
	}
	return capMiddle(b.String(), 48000)
}

func capMiddle(s string, max int) string {
	r := []rune(s)
	if len(r) <= max {
		return s
	}
	head := max * 2 / 3
	tail := max - head
	return string(r[:head]) + "\n\n…[transcript truncated]…\n\n" + string(r[len(r)-tail:])
}

func codexSummarize(ctx context.Context, transcript, model string) (string, error) {
	bin := resolveBin("codex",
		"/opt/homebrew/bin/codex", os.ExpandEnv("$HOME/.local/bin/codex"), "/usr/local/bin/codex")
	if bin == "" {
		return "", fmt.Errorf("codex CLI not found (needed for summaries)")
	}
	tmp, err := os.CreateTemp("", "recall-summary-*.txt")
	if err != nil {
		return "", err
	}
	tmpPath := tmp.Name()
	tmp.Close()
	defer os.Remove(tmpPath)

	cmdArgs := []string{"exec", "--ephemeral", "--skip-git-repo-check", "-s", "read-only", "-o", tmpPath}
	if model != "" {
		cmdArgs = append(cmdArgs, "-m", model)
	}
	cmdArgs = append(cmdArgs, summaryPrompt)

	timeout := summaryTimeout()
	callCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	cmd := exec.CommandContext(callCtx, bin, cmdArgs...)
	cmd.Stdin = strings.NewReader(transcript)
	cmd.Stdout = io.Discard
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if callCtx.Err() == context.DeadlineExceeded {
			return "", fmt.Errorf("codex exec timed out after %s", timeout)
		}
		return "", fmt.Errorf("codex exec failed: %v: %s", err, lastLines(stderr.String(), 5))
	}
	out, err := os.ReadFile(tmpPath)
	if err != nil {
		return "", err
	}
	summary := strings.TrimSpace(string(out))
	if summary == "" {
		return "", fmt.Errorf("codex produced an empty summary: %s", lastLines(stderr.String(), 5))
	}
	return summary, nil
}

// --- small helpers ----------------------------------------------------------

func resolveBin(name string, candidates ...string) string {
	if p, err := exec.LookPath(name); err == nil {
		return p
	}
	for _, c := range candidates {
		if fi, err := os.Stat(c); err == nil && !fi.IsDir() && fi.Mode()&0o111 != 0 {
			return c
		}
	}
	return ""
}

func lastLines(s string, n int) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	lines := strings.Split(s, "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, " | ")
}
