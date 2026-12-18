package index

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/store"
)

func TestEmbeddingCheckpointKeepsOnlyTenSlowestFiles(t *testing.T) {
	var stats Stats
	var all []FileStat
	check := func(s Stats, files []FileStat) {
		t.Helper()
		want := slices.Clone(files)
		sort.SliceStable(want, func(i, j int) bool { return want[i].Took > want[j].Took })
		want = want[:min(10, len(want))]
		if !slices.Equal(s.Files, want) {
			t.Fatalf("slowest files = %+v, want %+v", s.Files, want)
		}
	}
	for i := range 25 {
		f := FileStat{Path: fmt.Sprintf("text-%d", i), How: "new",
			Took: time.Duration(i/2) * time.Millisecond, order: i}
		all = append(all, f)
		stats.recordFile(f)
		check(stats, all)
	}

	// A previously omitted text file should enter the list when it becomes
	// expensive to embed. A checkpoint must leave the live stats intact.
	stats.PendingChunks, stats.Skipped = 7, 1
	text := all[0]
	f := FileStat{Path: text.Path, How: "remodeled", Took: time.Second, Embed: time.Second, Chunks: 2}
	next := stats
	next.Files = slices.Clone(stats.Files)
	next.recordEmbeddings(f, text, len(all), false)
	projected := slices.Clone(all)
	projected[0].Took, projected[0].Embed, projected[0].Chunks = time.Second, time.Second, 2
	check(next, projected)
	check(stats, all)
	if next.Chunks != 2 || next.PendingChunks != 5 || next.Skipped != 1 || next.Remodeled != 0 {
		t.Fatalf("text file checkpoint counters = %+v", next)
	}

	// More batches on the same file report cumulative progress. An unchanged
	// file with a committed batch is classified once as remodeled.
	f.Took, f.Embed, f.Chunks = 2*time.Second, 2*time.Second, 3
	next = stats
	next.Files = slices.Clone(stats.Files)
	next.recordEmbeddings(f, text, len(all), false)
	projected[0].Took, projected[0].Embed, projected[0].Chunks = 2*time.Second, 2*time.Second, 3
	check(next, projected)
	f = FileStat{Path: "unchanged", How: "remodeled", Took: time.Second, Embed: time.Second, Chunks: 1}
	next.recordEmbeddings(f, FileStat{}, len(all), true)
	f.order = len(all)
	check(next, append(projected, f))
	if next.Chunks != 4 || next.PendingChunks != 3 || next.Skipped != 0 || next.Remodeled != 1 {
		t.Fatalf("model switch checkpoint counters = %+v", next)
	}
	top := all[len(all)-1]
	f = FileStat{Path: top.Path, How: "remodeled", Took: 3 * time.Second, Chunks: 1}
	next.recordEmbeddings(f, top, len(all)+1, false)
	projected[len(projected)-1].Took += f.Took
	projected[len(projected)-1].Chunks = 1
	unchanged := FileStat{Path: "unchanged", How: "remodeled", Took: time.Second, Embed: time.Second,
		Chunks: 1, order: len(all)}
	check(next, append(projected, unchanged))
}

type noopProgress struct{ notes []string }

func (*noopProgress) Planned(int, int)            {}
func (*noopProgress) Embedding(int)               {}
func (*noopProgress) Started(int, string, string) {}
func (*noopProgress) Embedded(int, int)           {}
func (*noopProgress) Finished(int, FileStat)      {}
func (p *noopProgress) Note(msg string)           { p.notes = append(p.notes, msg) }

func TestIndexDoesNotPruneIncompleteSource(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores chmod 000")
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	claudeRoot := filepath.Join(home, ".claude", "projects")
	if err := os.MkdirAll(claudeRoot, 0o700); err != nil {
		t.Fatal(err)
	}
	st, err := store.Open(filepath.Join(home, "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	savedPath := filepath.Join(claudeRoot, "p", "keep.jsonl")
	if err := st.ReplaceFile(store.FileUpdate{
		Path: savedPath, Source: "claude", EmbedModel: embed.DefaultModel,
		Chunks: []store.Chunk{{Source: "claude", SessionID: "keep", Text: "precious vector", Embedding: []float32{1, 0}}},
	}, false); err != nil {
		t.Fatal(err)
	}
	if err := st.UpsertSession(store.SessionRow{
		Path: savedPath, Source: "claude", SessionID: "keep", Mode: "interactive",
	}); err != nil {
		t.Fatal(err)
	}

	if err := os.Chmod(claudeRoot, 0o000); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(claudeRoot, 0o700) })

	prog := &noopProgress{}
	stats, err := Run(context.Background(), st, embed.New(embed.DefaultModel), time.Now().Unix(), prog, nil)
	if err == nil || !strings.Contains(err.Error(), "incomplete discovery") {
		t.Fatalf("expected incomplete discovery error, got %v", err)
	}
	if stats.TextCompletedAt != 0 {
		t.Fatalf("incomplete scan should not stamp TextCompletedAt: got %d", stats.TextCompletedAt)
	}
	if stats.Deleted != 0 {
		t.Fatalf("incomplete scan deleted %d files, want 0", stats.Deleted)
	}
	if files, chunks, err := st.Counts(); err != nil || files != 1 || chunks != 1 {
		t.Fatalf("counts after incomplete scan = %d files, %d chunks (%v)", files, chunks, err)
	}
	if _, _, _, ok, err := st.SessionByID("keep"); err != nil || !ok {
		t.Fatalf("registry row pruned on incomplete scan: ok=%t err=%v", ok, err)
	}
	if len(prog.notes) == 0 || !strings.Contains(prog.notes[0], "skipping claude deletions") {
		t.Fatalf("expected scan warning note, got %v", prog.notes)
	}
}

func TestSplitTextBoundaries(t *testing.T) {
	if got := splitText("   \n\t ", 10); len(got) != 0 {
		t.Fatalf("whitespace split = %v", got)
	}
	s := strings.Repeat("é", 12)
	got := splitText(s, 5)
	if len(got) != 3 || got[0] != "ééééé" || got[1] != "ééééé" || got[2] != "éé" {
		t.Fatalf("rune split = %v", got)
	}
}
