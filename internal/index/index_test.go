package index

import (
	"fmt"
	"slices"
	"sort"
	"testing"
	"time"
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
