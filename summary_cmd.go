package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/ramsrib/recall-cli/internal/adapter"
	"github.com/ramsrib/recall-cli/internal/store"
)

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

const defaultSummaryTimeout = 3 * time.Minute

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

func (c *cli) runSummary(args []string) int {
	fs := flag.NewFlagSet("summary", flag.ContinueOnError)
	fs.SetOutput(c.stderr)
	fs.Usage = func() {
		fmt.Fprintln(c.stderr, "Usage: recall summary ID [ID...] [flags]")
		fmt.Fprintln(c.stderr, "Prints one compact JSON object per ID in order. Runs up to four generations via codex exec --ephemeral at once. Finds sessions before they are indexed.")
		fs.PrintDefaults()
	}
	model := fs.String("model", "", "codex model to use (default: codex's configured model)")
	refresh := fs.Bool("refresh", false, "ignore cache and regenerate")
	cachedOnly := fs.Bool("cached-only", false,
		"read the cache without requiring the transcript on a hit. Return an empty summary for a known session with no cache.")
	gistOnly := fs.Bool("gist", false, "omit full summary text from JSON output")
	pretty := fs.Bool("pretty", false, "print the gist for each session")
	flagArgs, ids := splitArgs(fs, args)
	if err := fs.Parse(flagArgs); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if len(ids) == 0 {
		fs.Usage()
		return 2
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	st, err := tryOpenStore()
	if err != nil {
		return c.fail(err)
	}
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
			result.location.source, result.text, result.cached, result.err = st.CachedSummaryByID(id, *model)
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
				r.text, r.cached, r.err = summarizeSession(ctx, c.stderr, st, r.location, r.id, *model, *refresh)
			}
		})
	}
	workers.Wait()

	failed := false
	enc := json.NewEncoder(c.stdout)
	for _, id := range ids {
		r := results[id]
		failed = failed || r.err != nil
		r.emit(c.stdout, enc, *gistOnly, *pretty, len(ids) > 1)
	}
	if ctx.Err() != nil {
		return 130
	}
	if failed {
		return 1
	}
	return 0
}

func summaryTimeout() time.Duration {
	if s := strings.TrimSpace(os.Getenv("RECALL_SUMMARY_TIMEOUT")); s != "" {
		if d, err := time.ParseDuration(s); err == nil && d > 0 {
			return d
		}
	}
	return defaultSummaryTimeout
}

func summarizeSession(ctx context.Context, stderr io.Writer, st *store.Store, location sessionLocation, id, model string, refresh bool) (string, bool, error) {
	src, path := location.source, location.path

	input, cached, mtime, err := summaryInput(st, src, id, path, model, refresh)
	if err != nil || cached {
		return input, cached, err
	}
	if strings.TrimSpace(input) == "" {
		return "", false, fmt.Errorf("no readable transcript at %s", path)
	}
	fmt.Fprintf(stderr, "summarizing %s via codex…\n", id)
	summary, err := codexSummarize(ctx, input, model)
	if err != nil {
		return "", false, err
	}
	if err := st.SetSummary(src, id, mtime, model, summary, time.Now().Unix()); err != nil {
		fmt.Fprintln(stderr, "recall: warning: failed to cache summary: "+err.Error())
	}
	return summary, false, nil
}

func summaryInput(st *store.Store, source, id, path, model string, refresh bool) (string, bool, int64, error) {
	sf, closeSession, err := adapter.OpenSession(path, source)
	if err != nil {
		return "", false, 0, err
	}
	defer closeSession()
	mtime, size, _, err := sf.Stamp()
	if err != nil {
		return "", false, 0, err
	}
	if source == adapter.SourceAgy {
		// A summary of only one copy of a session must not replace one of both.
		known, err := st.SessionSize(path)
		if err != nil {
			return "", false, 0, err
		}
		if unread := sf.Unread(); unread != nil && size < known {
			return "", false, 0, fmt.Errorf("part of this session can't be read now, so a saved summary is kept (--cached-only prints it): %w", unread)
		}
		if size > known {
			if err := st.SetSessionSize(path, size); err != nil {
				return "", false, 0, err
			}
		}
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

func (r *summaryResult) emit(stdout io.Writer, enc *json.Encoder, gistOnly, pretty, multiple bool) {
	if r.err != nil {
		if pretty {
			fmt.Fprintf(stdout, "%s\t%s\n", r.id, r.err)
		} else {
			_ = enc.Encode(summaryErrorResponse{SessionID: r.id, Error: r.err.Error()})
		}
		return
	}
	gist := summaryGist(r.text)
	if pretty {
		if multiple {
			fmt.Fprintf(stdout, "%s\t%s\n", r.id, gist)
		} else {
			fmt.Fprintln(stdout, gist)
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
	configureChildProcessGroup(cmd)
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
