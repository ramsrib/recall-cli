package store

import (
	"errors"
	"slices"
	"sort"
	"testing"
)

func TestScanEmbeddingsAndRowsByIDs(t *testing.T) {
	st, err := Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	const model, otherModel = "model@1024", "model@512"
	add := func(path, source, mode, embedModel, session, project string, ts int64, v []float32) {
		t.Helper()
		err := st.ReplaceFile(FileUpdate{Path: path, Source: source, Mode: mode, EmbedModel: embedModel,
			Chunks: []Chunk{{Source: source, SessionID: session, Project: project, Title: "Title",
				Role: "assistant", Text: "full chunk text", Ts: ts, Embedding: v}}}, false)
		if err != nil {
			t.Fatal(err)
		}
	}
	v := []float32{1.25, -2.5}
	add("/interactive", "claude", "interactive", model, "self", "/proj/one", 20, v)
	add("/exec", "claude", "exec", model, "exec", "/proj/one", 30, v)
	add("/codex", "codex", "interactive", model, "self", "/proj/two", 10, v)
	add("/other-dim", "claude", "interactive", otherModel, "other-dim", "/proj/one", 40, v)
	add("/empty", "claude", "interactive", model, "empty", "/proj/one", 50, nil)
	add("/legacy", "claude", "interactive", model, "", "", 0, v)
	if _, err := st.db.Exec(`UPDATE chunks SET session_id=NULL, ts=NULL, project=NULL, title=NULL, role=NULL, embed_model=NULL WHERE file_path='/legacy'`); err != nil {
		t.Fatal(err)
	}

	var interactiveID, legacyID int64
	for _, tc := range []struct {
		name, model string
		filter      Filter
		want        []string
	}{
		{"model", model, Filter{}, []string{"/codex", "/exec", "/interactive", "/legacy"}},
		{"all models", "", Filter{}, []string{"/codex", "/exec", "/interactive", "/legacy", "/other-dim"}},
		{"different dimension", otherModel, Filter{}, []string{"/other-dim"}},
		{"exclude exec", model, Filter{ExcludeExec: true}, []string{"/codex", "/interactive", "/legacy"}},
		{"source", model, Filter{Source: "codex"}, []string{"/codex"}},
		{"project", model, Filter{Project: "oj/one"}, []string{"/exec", "/interactive"}},
		{"since", model, Filter{Since: 20}, []string{"/exec", "/interactive"}},
		{"exclude Claude self", model, Filter{ExcludeSessions: []SessionRef{{Source: "claude", SessionID: "self"}}}, []string{"/codex", "/exec", "/legacy"}},
		{"combined", model, Filter{ExcludeExec: true, Source: "claude", Since: 20, Project: "one"}, []string{"/interactive"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var paths []string
			err := st.ScanEmbeddings(tc.filter, tc.model, func(id int64, source, sessionID, path, mode string, ts int64, emb []byte) error {
				paths = append(paths, path)
				if !slices.Equal(emb, encodeVec(v)) {
					t.Errorf("%s: raw vector %x", path, emb)
				}
				switch path {
				case "/interactive":
					interactiveID = id
					if source != "claude" || sessionID != "self" || mode != "interactive" || ts != 20 {
						t.Errorf("interactive metadata: %q %q %q %d", source, sessionID, mode, ts)
					}
				case "/legacy":
					legacyID = id
					if sessionID != "" || ts != 0 {
						t.Errorf("legacy metadata: %q %d", sessionID, ts)
					}
				}
				return nil
			})
			sort.Strings(paths)
			if err != nil || !slices.Equal(paths, tc.want) {
				t.Fatalf("paths = %v, err = %v; want %v", paths, err, tc.want)
			}
		})
	}
	stop := errors.New("stop scanning")
	calls := 0
	if err := st.ScanEmbeddings(Filter{}, model, func(int64, string, string, string, string, int64, []byte) error {
		calls++
		return stop
	}); !errors.Is(err, stop) || calls != 1 {
		t.Fatalf("scan callback invoked %d times with error %v", calls, err)
	}

	ids := make([]int64, 1000)
	ids[0], ids[1], ids[len(ids)-1] = interactiveID, interactiveID, legacyID
	rows, err := st.RowsByIDs(ids)
	if err != nil || len(rows) != 2 {
		t.Fatalf("RowsByIDs: %+v, %v", rows, err)
	}
	r := rows[interactiveID]
	if r.ID != interactiveID || r.Source != "claude" || r.SessionID != "self" || r.Project != "/proj/one" ||
		r.Title != "Title" || r.Role != "assistant" || r.Text != "full chunk text" || r.Path != "/interactive" ||
		r.Mode != "interactive" || r.Ts != 20 || r.Embedding != nil {
		t.Fatalf("hydrated row: %+v", r)
	}
	r = rows[legacyID]
	if r.ID != legacyID || r.SessionID != "" || r.Title != "" || r.Project != "" || r.Role != "" || r.Ts != 0 || r.Embedding != nil {
		t.Fatalf("hydrated legacy row: %+v", r)
	}
	if rows, err := st.RowsByIDs(nil); err != nil || len(rows) != 0 {
		t.Fatalf("empty RowsByIDs: %+v, %v", rows, err)
	}
}
