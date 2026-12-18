package main

import (
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/index"
)

// heartbeat is how often line mode reports a file that is still embedding.
const heartbeat = 15 * time.Second

// progress prints index events to w (normally stderr). On a terminal, the file
// in flight is one line rewritten in place and every finished file gets a
// permanent line. Anywhere else (an agent, a log, a GUI client reading lines),
// output is plain lines: one per finished file, plus a heartbeat every few
// seconds for a file that takes long, so a slow pass never looks hung and a
// fast one stays short. A ticker keeps both going while a single embedding
// request is slow, since no event arrives until it returns.
type progress struct {
	w    io.Writer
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

func newProgress(w io.Writer, tty bool, em *embed.Client) *progress {
	p := &progress{w: w, tty: tty, em: em, stop: make(chan struct{}), last: time.Now()}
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
		fmt.Fprint(p.w, "\r\033[K"+fitWidth(line, termWidth()))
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
	fmt.Fprintln(p.w, line)
	p.last = time.Now()
}

// clear removes the rewritable line, if one is showing. Callers hold p.mu.
func (p *progress) clear() {
	if p.live {
		fmt.Fprint(p.w, "\r\033[K")
		p.live = false
	}
}

// --- formatting -------------------------------------------------------------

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
