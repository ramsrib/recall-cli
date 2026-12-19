package store

import (
	"encoding/json"
	"maps"
	"slices"
	"testing"
)

func TestIndexRunJSONKeys(t *testing.T) {
	keys := func(object map[string]json.RawMessage) []string { return slices.Sorted(maps.Keys(object)) }
	// Set every omitempty field so its key is serialized too.
	data, err := json.Marshal(IndexRun{id: 1, Error: "e", TextCompletedAt: 1, Files: []RunFile{{}}})
	if err != nil {
		t.Fatal(err)
	}
	var run map[string]json.RawMessage
	if err := json.Unmarshal(data, &run); err != nil {
		t.Fatal(err)
	}
	want := []string{"appended", "changed", "chunks", "deleted", "duration_ms", "embed_error", "embed_ms",
		"error", "files", "host", "interactive", "model", "new", "pending_chunks", "remodeled", "skipped",
		"started_at", "status", "text_completed_at"}
	if got := keys(run); !slices.Equal(got, want) {
		t.Errorf("index run keys = %v, want %v; clients read these snake_case names", got, want)
	}
	// The same encoding is stored in index_runs.files.
	var files []map[string]json.RawMessage
	if err := json.Unmarshal(run["files"], &files); err != nil || len(files) != 1 {
		t.Fatalf("files = %s (%v)", run["files"], err)
	}
	if got, want := keys(files[0]), []string{"chunks", "embed_ms", "how", "ms", "path"}; !slices.Equal(got, want) {
		t.Errorf("run file keys = %v, want %v; clients read these snake_case names", got, want)
	}
}
