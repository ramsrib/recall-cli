// Session-management commands. They round out the CLI on their own, and they are
// also the API that the recall-app desktop client is built on
// (https://github.com/ramsrib/recall-app):
//
//	recall list                 one row per session (+ pin/summary state)
//	recall pin / unpin <id>     manage pinned sessions
//	recall summary <id>         concise per-session overview (via codex), cached (summary_cmd.go)
//	recall resume <id>          emit the resume command + cwd for a session
//
// `resume` PRINTS a resume command that carries --dangerously-skip-permissions
// (Claude) or --dangerously-bypass-approvals-and-sandbox (Codex). It never
// executes it; running it is the caller's explicit choice.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"text/tabwriter"
	"time"

	"github.com/kballard/go-shellquote"
	"github.com/ramsrib/recall-cli/internal/adapter"
	"github.com/ramsrib/recall-cli/internal/index"
	"github.com/ramsrib/recall-cli/internal/store"
)

// --- recall list ------------------------------------------------------------

func (c *cli) runList(args []string) int {
	fs := flag.NewFlagSet("list", flag.ContinueOnError)
	fs.SetOutput(c.stderr)
	fs.Usage = func() {
		fmt.Fprintln(c.stderr, "Usage: recall list [flags]")
		fmt.Fprintln(c.stderr, "Lists sessions from disk, using the first user prompt when a session has no saved title.")
		fs.PrintDefaults()
	}
	source := fs.String("source", "", "claude|codex|agy")
	project := fs.String("project", "", "substring match on project path")
	since := fs.String("since", "", "only sessions on/after this date (YYYY-MM-DD, RFC3339, or relative like 7d, 2w, 24h)")
	limit := fs.Int("limit", 0, "max sessions (0 = all)")
	mode := fs.String("mode", "interactive",
		"`MODE` selects interactive, exec, or all. Default hides non-interactive and headless runs.")
	pretty := fs.Bool("pretty", false, "human-readable table (default: compact JSON)")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() > 0 {
		return c.usageError(fmt.Errorf("unexpected arguments for list: %s", strings.Join(fs.Args(), " ")))
	}
	if *source != "" && !adapter.ValidSource(*source) {
		return c.usageError(fmt.Errorf("unknown --source %q (want claude, codex, or agy)", *source))
	}
	switch *mode {
	case "interactive", "exec", "all":
	default:
		return c.usageError(fmt.Errorf("unknown --mode %q (want interactive, exec, or all)", *mode))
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

	// Reconcile the sessions registry with disk so new sessions show up without a
	// reindex. Cheap: unchanged files cost only a stat (open-only-changed).
	if err := index.RefreshSessions(context.Background(), st); err != nil {
		fmt.Fprintln(c.stderr, "recall: warning: session refresh failed: "+err.Error())
	}

	f := store.Filter{Source: *source, Project: *project, Since: sinceTs}
	all, err := st.ListSessions(f)
	if err != nil {
		return c.fail(err)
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
		_ = json.NewEncoder(c.stdout).Encode(sessions)
		return 0
	}
	if len(sessions) == 0 {
		fmt.Fprintln(c.stderr, "no sessions found")
		return 0
	}
	w := tabwriter.NewWriter(c.stdout, 0, 2, 2, ' ', 0)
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
	return 0
}

// --- recall pin / unpin -----------------------------------------------------

type pinResponse struct {
	Pinned    bool   `json:"pinned"`
	SessionID string `json:"session_id"`
	Source    string `json:"source"`
}

func (c *cli) runPin(args []string, pin bool) int {
	name := "pin"
	if !pin {
		name = "unpin"
	}
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(c.stderr)
	source := fs.String("source", "", "claude|codex|agy (auto-detected if omitted)")
	flagArgs, pos := splitArgs(fs, args)
	if err := fs.Parse(flagArgs); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if len(pos) != 1 {
		return c.usageError(fmt.Errorf("usage: recall %s <session-id> [--source claude|codex|agy]", name))
	}
	if *source != "" && !adapter.ValidSource(*source) {
		return c.usageError(fmt.Errorf("unknown --source %q (want claude, codex, or agy)", *source))
	}
	id := pos[0]

	st, err := tryOpenStore()
	if err != nil {
		return c.fail(err)
	}
	defer st.Close()

	src := *source
	if src == "" && !pin {
		// Check the pins table directly so unpin still works after a
		// deleted transcript has been pruned from the sessions registry.
		if s, ok, err := st.PinnedSourceByID(id); err != nil {
			return c.fail(err)
		} else if ok {
			src = s
		}
	}
	if pin || src == "" {
		loc, err := sessionLookup(st)(id)
		if err != nil {
			return c.fail(err)
		}
		if src != "" && src != loc.source {
			return c.fail(fmt.Errorf("session %q is a %s session, not %s", id, loc.source, src))
		}
		src = loc.source
	}
	if pin {
		err = st.Pin(src, id, time.Now().Unix())
	} else {
		err = st.Unpin(src, id)
	}
	if err != nil {
		return c.fail(err)
	}
	_ = json.NewEncoder(c.stdout).Encode(pinResponse{
		Pinned: pin, SessionID: id, Source: src,
	})
	return 0
}

// --- recall resume ----------------------------------------------------------

type resumeResponse struct {
	Command   string `json:"command"`
	Cwd       string `json:"cwd"`
	Path      string `json:"path"`
	SessionID string `json:"session_id"`
	Source    string `json:"source"`
}

func (c *cli) runResume(args []string) int {
	fs := flag.NewFlagSet("resume", flag.ContinueOnError)
	fs.SetOutput(c.stderr)
	fs.Usage = func() {
		fmt.Fprintln(c.stderr, "Usage: recall resume ID")
		fmt.Fprintln(c.stderr, "Prints the resume command and working directory. Finds sessions on disk before they are indexed.")
	}
	flagArgs, pos := splitArgs(fs, args)
	if err := fs.Parse(flagArgs); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if len(pos) != 1 {
		return c.usageError(fmt.Errorf("usage: recall resume <session-id>"))
	}
	id := pos[0]

	st, err := tryOpenStore()
	if err != nil {
		return c.fail(err)
	}
	defer st.Close()
	session, err := sessionLookup(st)(id)
	if err != nil {
		return c.fail(err)
	}
	cwd := session.project
	if cwd == "" {
		cwd, _ = os.UserHomeDir()
	}
	command := resumeCommand(session.source, id, cwd)
	if store.IsArchived(session.source, session.path) {
		// Codex can't resume a session by ID while it is archived.
		command = "codex unarchive " + id + " && " + command
	}
	_ = json.NewEncoder(c.stdout).Encode(resumeResponse{
		Command:   command,
		Cwd:       cwd,
		Path:      session.path,
		SessionID: id,
		Source:    session.source,
	})
	return 0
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
			// An unreadable source must not hide sessions found in the others.
			refreshErr := refresh()
			src, project, path, ok, err = st.SessionByID(id)
			if err != nil {
				return sessionLocation{}, err
			}
			if !ok || !exists(path, src) {
				if refreshErr != nil {
					return sessionLocation{}, fmt.Errorf("session %q not found: %w", id, refreshErr)
				}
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
