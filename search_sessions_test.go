package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ramsrib/recall-cli/internal/embed"
	"github.com/ramsrib/recall-cli/internal/search"
	"github.com/ramsrib/recall-cli/internal/store"
)

func TestSearchDropsMissingTranscriptsBeforeLimit(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	test := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", test.URL)
	st := fixtureStore(t)
	if err := st.SetMeta("embed_model", "fixture"); err != nil {
		t.Fatal(err)
	}
	add := func(id, text string, count int) string {
		t.Helper()
		path := claudeTranscript(t, id, claudeUser(id, text))
		u := store.FileUpdate{Path: path, Source: "claude", EmbedModel: "fixture"}
		for range count {
			u.Chunks = append(u.Chunks, store.Chunk{
				Source: "claude", SessionID: id, Title: text, Text: text, Embedding: []float32{1, 0},
			})
		}
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
		return path
	}
	gone := add("gone", "jade lily", 325)
	add("keep-one", "searchable jade lily prompt with other words", 1)
	add("keep-two", "another searchable jade lily prompt with other words", 1)
	if err := os.Remove(gone); err != nil {
		t.Fatal(err)
	}

	for _, flags := range [][]string{
		{"--mode", "lexical"}, {"--mode", "hybrid"}, {"--mode", "semantic"}, {"--all"},
		{"--mode", "lexical", "--include-exec"}, {"--all", "--include-exec"},
	} {
		out, notes, code := recallCLI(t, append([]string{"jade lily", "--limit", "2"}, flags...)...)
		hits := readJSON[[]search.Result](t, out)
		if code != 0 || len(hits) != 2 || hits[0].SessionID == "gone" || hits[1].SessionID == "gone" {
			t.Errorf("search %v: code %d, %s\n%s", flags, code, out, notes)
		}
	}
	if files, _, err := st.Counts(); err != nil || files != 3 {
		t.Fatalf("search modified the index: %d files (%v)", files, err)
	}
}

func TestAllChoosesLiveCopyBeforeIntersectingTerms(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	st := fixtureStore(t)
	writeCopy := func(file, body string) string {
		t.Helper()
		path := claudeTranscript(t, file, claudeUser("same-id", body))
		if err := st.ReplaceFile(store.FileUpdate{Path: path, Source: "claude",
			Chunks: []store.Chunk{{Source: "claude", SessionID: "same-id", Text: body}}}, false); err != nil {
			t.Fatal(err)
		}
		return path
	}
	gone := writeCopy("gone-copy", "periwinkle periwinkle archived")
	live := writeCopy("live-copy", "look through this surviving transcript for a periwinkle example")
	out, notes, code := recallCLI(t, "periwinkle", "--all")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 || hits[0].Path != gone {
		t.Fatalf("fixture should rank the soon-to-be-deleted path first: %d, %s\n%s", code, out, notes)
	}
	if err := os.Remove(gone); err != nil {
		t.Fatal(err)
	}
	out, notes, code = recallCLI(t, "periwinkle", "--all")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 || hits[0].Path != live {
		t.Fatalf("expected surviving duplicate: %d, %s\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "periwinkle archived", "--all")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 0 {
		t.Fatalf("term on a deleted copy should not contribute: %d, %s\n%s", code, out, notes)
	}
}

func TestSearchHonorsAnEmptyCurrentRegistryTitle(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := filepath.Join(home, ".codex", "sessions", "fixture")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "rollout-fixture.jsonl")
	const transcript = `{"type":"session_meta","payload":{"id":"legacy-codex","cwd":"/tmp/fixture","source":"cli"}}
{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"[Pasted text #1 +10 lines]"}]}}
{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"The salvia answer."}]}}
`
	if err := os.WriteFile(path, []byte(transcript), 0o600); err != nil {
		t.Fatal(err)
	}
	st := fixtureStore(t)
	u := store.FileUpdate{Path: path, Source: "codex", EmbedModel: "m", Chunks: []store.Chunk{
		{Source: "codex", SessionID: "legacy-codex", Title: "[Pasted text #1 +10 lines]", Text: "The salvia answer.", Embedding: []float32{1}},
	}}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	out, notes, code := recallCLI(t, "list")
	if rows := readJSON[[]store.SessionMeta](t, out); code != 0 || len(rows) != 1 || rows[0].Title != "" {
		t.Fatalf("registry should remove the pasted title: %d, %s\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "salvia", "--mode", "lexical")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 || hits[0].Title != "" {
		t.Fatalf("search should use the empty registry title: %d, %s\n%s", code, out, notes)
	}
}

func TestExistingUntitledSessionSearchListAndRegistry(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	path := claudeTranscript(t, "old", claudeUser("old", "<command-name>/clear</command-name>")+
		claudeUser("old", "<system-reminder>ignore this</system-reminder> Track  the snowdrop\n\nrollout.")+
		claudeUser("old", "Find the orchid decision."))
	st := fixtureStore(t)
	if err := st.ReplaceFile(store.FileUpdate{Path: path, Source: "claude", EmbedModel: "fixture",
		Chunks: []store.Chunk{{Source: "claude", SessionID: "old", Text: "Find the orchid decision.", Embedding: []float32{0, 1}}}}, false); err != nil {
		t.Fatal(err)
	}
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.UpsertSession(store.SessionRow{
		Path: path, Source: "claude", SessionID: "old", Title: "old injected title",
		MtimeNs: fi.ModTime().UnixNano(), Size: fi.Size(),
	}); err != nil {
		t.Fatal(err)
	}
	db := rawIndexDB(t)
	agyExec(t, db, "UPDATE sessions SET title_version=0")
	t.Setenv("OLLAMA_HOST", closedOllama(t))

	const title = "Track the snowdrop rollout."
	out, notes, code := recallCLI(t, "orchid", "--mode", "lexical", "--pretty")
	if code != 0 || !strings.Contains(out, title) {
		t.Fatalf("search before registry refresh: code %d, %s\n%s", code, out, notes)
	}
	out, notes, code = recallCLI(t, "list")
	rows := readJSON[[]store.SessionMeta](t, out)
	if code != 0 || len(rows) != 1 || rows[0].Title != title {
		t.Fatalf("list after registry refresh: code %d, %s\n%s", code, out, notes)
	}
	if got, ok := st.SessionTitle(path); !ok || got != title {
		t.Fatalf("registry title = %q (%v)", got, ok)
	}
	if chunks, err := st.Candidates(store.Filter{}, "fixture"); err != nil || len(chunks) != 1 || chunks[0].Embedding[1] != 1 {
		t.Fatalf("original vectors changed: %+v (%v)", chunks, err)
	}
}

func TestSearchHidesOnlyTheCallingClaudeSession(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "shared-id")
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	st := fixtureStore(t)
	if err := st.SetMeta("embed_model", "fixture"); err != nil {
		t.Fatal(err)
	}
	const short, long = "marigold", "find the marigold discussion in this transcript"
	path := claudeTranscript(t, "same-file", claudeUser("other-session", short)+claudeUser("shared-id", long))
	for _, u := range []store.FileUpdate{
		{Path: path, Source: "claude", EmbedModel: "fixture", Chunks: []store.Chunk{
			{Source: "claude", SessionID: "other-session", Text: short, Embedding: []float32{1, 0}},
			{Source: "claude", SessionID: "shared-id", Text: long, Embedding: []float32{0, 1}},
		}},
		{Path: claudeTranscript(t, "codex-fixture", ""), Source: "codex", EmbedModel: "fixture", Chunks: []store.Chunk{
			{Source: "codex", SessionID: "shared-id", Text: short, Embedding: []float32{1, 0}},
		}},
	} {
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
	}
	modes := [][]string{{"--mode", "lexical"}, {"--mode", "hybrid"}, {"--mode", "semantic"}, {"--all"}}
	for _, flags := range modes {
		out, notes, code := recallCLI(t, append([]string{"marigold"}, flags...)...)
		hits := readJSON[[]search.Result](t, out)
		if code != 0 || len(hits) != 2 {
			t.Errorf("search %v should keep the other Claude session and Codex: code %d, %s\n%s", flags, code, out, notes)
		}
		for _, hit := range hits {
			if hit.Source == "claude" && hit.SessionID == "shared-id" {
				t.Errorf("search %v leaked the calling Claude session: %+v", flags, hit)
			}
		}
		out, notes, code = recallCLI(t, append([]string{"marigold", "--include-self"}, flags...)...)
		if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 3 {
			t.Errorf("search %v --include-self should keep all sessions: code %d, %s\n%s", flags, code, out, notes)
		}
	}
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	out, notes, code := recallCLI(t, "marigold", "--mode", "lexical")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 3 {
		t.Errorf("outside Claude Code all sessions should appear: code %d, %s\n%s", code, out, notes)
	}
}

func TestHybridCallerDoesNotFillLexicalCandidateWindow(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "caller")
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	st := fixtureStore(t)
	if err := st.SetMeta("embed_model", "fixture"); err != nil {
		t.Fatal(err)
	}
	add := func(id, text string, count int, vector []float32) {
		t.Helper()
		u := store.FileUpdate{Path: claudeTranscript(t, id, claudeUser(id, text)), Source: "claude", EmbedModel: "fixture"}
		for range count {
			u.Chunks = append(u.Chunks, store.Chunk{Source: "claude", SessionID: id, Text: text, Embedding: vector})
		}
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
	}
	add("caller", "lavender", 310, []float32{1, 0})
	add("keyword-only", "find the genuine lavender discussion", 1, nil)
	add("semantic-a", "unrelated content A", 1, []float32{1, 0})
	add("semantic-b", "unrelated content B", 1, []float32{1, 0})
	out, notes, code := recallCLI(t, "lavender", "--limit", "2")
	hits := readJSON[[]search.Result](t, out)
	for _, hit := range hits {
		if code == 0 && len(hits) == 2 && hit.SessionID == "keyword-only" {
			return
		}
	}
	t.Fatalf("hybrid search should retain the keyword-only result: %d, %s\n%s", code, out, notes)
}

func TestAllSerializesFilteredEmptyResultsAsArray(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	st := fixtureStore(t)
	path := claudeTranscript(t, "deleted", claudeUser("deleted", "bergenia"))
	if err := st.ReplaceFile(store.FileUpdate{Path: path, Source: "claude", Chunks: []store.Chunk{
		{Source: "claude", SessionID: "deleted", Text: "bergenia"},
	}}, false); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	out, notes, code := recallCLI(t, "bergenia", "--all")
	if code != 0 || out != "[]\n" {
		t.Fatalf("empty --all stdout: %d, %q\n%s", code, out, notes)
	}
}

func TestSemanticSearchSkipsLegacyEmptyVectorsBeforeLockedRepair(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	st := fixtureStore(t)
	const model = "legacy-model"
	if err := st.SetMeta("embed_model", model); err != nil {
		t.Fatal(err)
	}
	path := claudeTranscript(t, "legacy", claudeUser("legacy", "Legacy hellebore."))
	if err := st.ReplaceFile(store.FileUpdate{Path: path, Source: "claude", EmbedModel: model, Chunks: []store.Chunk{
		{Source: "claude", SessionID: "legacy", Text: "Legacy hellebore.", Embedding: []float32{1, 0}},
	}}, false); err != nil {
		t.Fatal(err)
	}
	db := rawIndexDB(t)
	if _, err := db.Exec("UPDATE chunks SET embedding=X''"); err != nil {
		t.Fatal(err)
	}
	out, notes, code := recallCLI(t, "unrelated", "--mode", "semantic")
	if code != 0 || out != "[]\n" || !strings.Contains(notes, "1 chunk not yet embedded") {
		t.Fatalf("semantic search before repair: %d, %q\n%s", code, out, notes)
	}
	var size int
	if err := db.QueryRow("SELECT length(embedding) FROM chunks").Scan(&size); err != nil || size != 0 {
		t.Fatalf("search should leave locked repair to the indexer: length %d (%v)", size, err)
	}
}

func TestSearchCLIRerankerFailureKeepsRetrievalResults(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	t.Setenv("RECALL_RERANK_HOST", closedOllama(t))
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	st := fixtureStore(t)
	if err := st.SetMeta("embed_model", "fixture"); err != nil {
		t.Fatal(err)
	}
	for i, id := range []string{"first", "second"} {
		u := store.FileUpdate{Path: claudeTranscript(t, id, claudeUser(id, "orchid")), Source: "claude", EmbedModel: "fixture",
			Chunks: []store.Chunk{{Source: "claude", SessionID: id, Title: id, Text: "orchid", Ts: int64(i), Embedding: []float32{1, float32(i)}}}}
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
	}
	for _, mode := range []string{"hybrid", "lexical", "semantic"} {
		t.Run(mode, func(t *testing.T) {
			want, notes, code := recallCLI(t, "orchid", "--mode", mode, "--rerank-host=")
			if code != 0 || len(readJSON[[]search.Result](t, want)) != 2 || strings.Contains(notes, "reranking failed") {
				t.Fatalf("baseline search: code %d, %s\n%s", code, want, notes)
			}
			got, notes, code := recallCLI(t, "--mode", mode, "orchid")
			if code != 0 || got != want || !strings.Contains(notes, "reranking failed, using retrieval order") {
				t.Fatalf("reranking fallback: code %d, %s\n%s; want %s", code, got, notes, want)
			}
		})
	}
}

func TestSearchCLIReranksPastTheDefaultWindow(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	st := fixtureStore(t)
	path := claudeTranscript(t, "fixture", claudeUser("fixture", "orchid"))
	const n = 60
	u := store.FileUpdate{Path: path, Source: "claude"}
	for i := range n {
		u.Chunks = append(u.Chunks, store.Chunk{Source: "claude", SessionID: fmt.Sprint(i), Title: "Fixture", Text: "orchid"})
	}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Query     string   `json:"query"`
			Model     string   `json:"model"`
			Documents []string `json:"documents"`
			TopN      int      `json:"top_n"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body.Query != "orchid" || body.Model != "cross-encoder" || len(body.Documents) != n || body.TopN != n {
			t.Errorf("unexpected rerank request: %+v", body)
		}
		_, _ = io.WriteString(w, `{"results":[{"index":59,"relevance_score":0.99}]}`)
	}))
	defer server.Close()
	t.Setenv("RECALL_RERANK_MODEL", "environment-model")
	out, notes, code := recallCLI(t, "--rerank-host", server.URL, "--rerank-top", "60", "orchid", "--mode", "lexical", "--rerank-model", "cross-encoder", "--limit", "1")
	hits := readJSON[[]search.Result](t, out)
	if code != 0 || len(hits) != 1 || hits[0].SessionID != "59" || hits[0].Score != 0.99 {
		t.Fatalf("reranked search: code %d, %s\n%s", code, out, notes)
	}
}

func TestSearchCLIRerankFusion(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	st := fixtureStore(t)
	u := store.FileUpdate{Path: claudeTranscript(t, "fixture", claudeUser("fixture", "orchid")), Source: "claude", EmbedModel: embed.DefaultModel}
	for _, id := range []string{"first", "second", "third"} { // equal scores rank in insertion order
		u.Chunks = append(u.Chunks, store.Chunk{Source: "claude", SessionID: id, Title: "Fixture", Text: "orchid", Embedding: []float32{1, 0}})
	}
	if err := st.ReplaceFile(u, false); err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"results":[{"index":1,"score":3},{"index":0,"score":2},{"index":2,"score":1}]}`)
	}))
	defer server.Close()
	for _, tc := range []struct {
		args []string
		want []string
	}{
		{nil, []string{"second", "first", "third"}},
		{[]string{"--rerank-fusion", "pure"}, []string{"second", "first", "third"}},
		{[]string{"--rerank-fusion", "rrf"}, []string{"first", "second", "third"}},
		{[]string{"--rerank-fusion=rrf", "--rerank-top", "1"}, []string{"first", "second", "third"}},
	} {
		out, notes, code := recallCLI(t, append([]string{"orchid", "--mode", "lexical", "--rerank-host", server.URL}, tc.args...)...)
		var got []string
		for _, hit := range readJSON[[]search.Result](t, out) {
			got = append(got, hit.SessionID)
		}
		if code != 0 || !slices.Equal(got, tc.want) || notes != "" {
			t.Errorf("%v: code %d, order %v, want %v\n%s", tc.args, code, got, tc.want, notes)
		}
	}

	out, notes, code := recallCLI(t, "orchid", "--mode", "lexical", "--rerank-host", closedOllama(t), "--rerank-fusion", "rrf")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 3 || hits[0].SessionID != "first" ||
		!strings.Contains(notes, "reranking failed, using retrieval order") {
		t.Errorf("rrf with the reranker down: code %d, %s\n%s", code, out, notes)
	}

	for _, tc := range []struct{ arg, message string }{
		{"--rerank-fusion=blend", `bad --rerank-fusion "blend" (want pure or rrf)`},
		{"--rerank-fusion=", `bad --rerank-fusion "" (want pure or rrf)`},
		{"--rerank-top=0", "bad --rerank-top 0 (want at least 1"},
		{"--rerank-top=-3", "bad --rerank-top -3 (want at least 1"},
	} {
		// Invalid values are refused even when reranking is off.
		for _, host := range []string{"", server.URL} {
			out, notes, code := recallCLI(t, "orchid", "--mode", "lexical", "--rerank-host="+host, tc.arg)
			if code != 2 || out != "" || !strings.Contains(notes, tc.message) {
				t.Errorf("%s with host %q: code %d, %q\n%s", tc.arg, host, code, out, notes)
			}
		}
	}
}

func TestLexicalRankingPhrasesPathsAndSessionFusion(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	st := fixtureStore(t)
	if err := st.SetMeta("embed_model", "fixture"); err != nil {
		t.Fatal(err)
	}
	query := makeVectors([]string{"any query"})[0]
	opposite := make([]float32, len(query))
	for i := range query {
		opposite[i] = -query[i]
	}
	add := func(id string, chunks ...store.Chunk) {
		t.Helper()
		for i := range chunks {
			chunks[i].Source, chunks[i].SessionID = "claude", id
		}
		if err := st.ReplaceFile(store.FileUpdate{Path: claudeTranscript(t, id, claudeUser(id, id)), Source: "claude",
			EmbedModel: "fixture", Chunks: chunks}, false); err != nil {
			t.Fatal(err)
		}
	}
	padding := strings.Repeat("unrelated prose about gardens ", 45)
	add("path", store.Chunk{Text: padding + "run ~/.local/bin/helper add for the task"})
	add("path-words", store.Chunk{Text: "helper"}, store.Chunk{Text: "local"}, store.Chunk{Text: "bin"})
	add("phrase", store.Chunk{Text: padding + "this looks like a fallback to me"})
	add("phrase-words", store.Chunk{Text: "a fallback looks right, like that"})
	add("strict", store.Chunk{Text: padding + "the webhook handler needs a retry"})
	add("relaxed", store.Chunk{Text: "webhook webhook webhook"})
	// One session is found by meaning in one chunk and by keyword in another.
	// Each rival is the best result for only one of the two.
	add("fused", store.Chunk{Text: "nothing shared", Embedding: query}, store.Chunk{Text: "some hollyhock talk among other words"})
	add("fused-semantic", store.Chunk{Text: "nothing either", Embedding: query})
	add("fused-lexical", store.Chunk{Text: "hollyhock", Embedding: opposite})

	for _, tc := range []struct {
		want []string
		args []string
		text string
	}{
		{[]string{"path", "path-words"}, []string{"local/bin/helper", "--mode", "lexical"}, "~/.local/bin/helper"},
		{[]string{"path", "path-words"}, []string{"local/bin/helper", "--all"}, "~/.local/bin/helper"},
		{[]string{"phrase"}, []string{`"looks like a fallback"`, "--mode", "lexical"}, "looks like a fallback"},
		{[]string{"phrase"}, []string{`"looks like a fallback"`, "--all"}, "looks like a fallback"},
		{[]string{"strict", "relaxed"}, []string{"webhook retries", "--mode", "lexical"}, "webhook handler"},
		{[]string{"fused"}, []string{"hollyhock", "--limit", "1"}, "hollyhock talk"},
	} {
		out, notes, code := recallCLI(t, tc.args...)
		var got []string
		hits := readJSON[[]search.Result](t, out)
		for _, hit := range hits {
			got = append(got, hit.SessionID)
		}
		if code != 0 || !slices.Equal(got, tc.want) {
			t.Errorf("%v: code %d, sessions %v, want %v\n%s", tc.args, code, got, tc.want, notes)
		} else if !strings.Contains(hits[0].Snippet, tc.text) {
			t.Errorf("%v: snippet misses the match: %q", tc.args, hits[0].Snippet)
		}
	}
}

func TestRelaxedHitsDoNotHideStrictHitBehindDeletedRows(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	st := fixtureStore(t)
	add := func(id, text string, count int) string {
		t.Helper()
		u := store.FileUpdate{Path: claudeTranscript(t, id, claudeUser(id, text)), Source: "claude"}
		for range count {
			u.Chunks = append(u.Chunks, store.Chunk{Source: "claude", SessionID: id, Text: text})
		}
		if err := st.ReplaceFile(u, false); err != nil {
			t.Fatal(err)
		}
		return u.Path
	}
	padding := strings.Repeat("unrelated prose about gardens ", 20)
	gone := add("gone", "webhook retry "+padding, 300)
	add("live-strict", "webhook retry "+padding+padding, 1)
	add("live-relaxed", strings.Repeat("webhook ", 12), 1) // short, so it scores above them all
	if err := os.Remove(gone); err != nil {
		t.Fatal(err)
	}
	// Without this the relaxed hit could not end the search early.
	if rows, err := st.Lexical(`"webhook" AND "retry"`, store.Filter{}, 301); err != nil || len(rows) != 301 || rows[300].SessionID != "live-strict" {
		t.Fatalf("fixture should put the live strict hit at row 301: %d rows (%v)", len(rows), err)
	}
	if rows, err := st.Lexical(`"webhook" OR "retry"`, store.Filter{}, 300); err != nil || !slices.ContainsFunc(rows, func(r store.Row) bool { return r.SessionID == "live-relaxed" }) {
		t.Fatalf("fixture should put the relaxed hit in the first window (%v)", err)
	}
	out, notes, code := recallCLI(t, "webhook retry", "--mode", "lexical", "--limit", "1")
	if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 || hits[0].SessionID != "live-strict" {
		t.Fatalf("want the live strict hit: %d, %s\n%s", code, out, notes)
	}
}

func TestExactPathOutranksScatteredWords(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	st := fixtureStore(t)
	if err := st.SetMeta("embed_model", "fixture"); err != nil {
		t.Fatal(err)
	}
	near := makeVectors([]string{"any query"})[0]
	far := make([]float32, len(near))
	for i := range near {
		far[i] = -near[i]
	}
	const scattered = "local at bin eventually helper"
	exact := strings.Repeat("unrelated prose about gardens ", 45) + "run ~/.local/bin/helper to add it"
	add := func(id string, chunks ...store.Chunk) {
		t.Helper()
		for i := range chunks {
			chunks[i].Source, chunks[i].SessionID = "claude", id
		}
		if err := st.ReplaceFile(store.FileUpdate{Path: claudeTranscript(t, id, claudeUser(id, id)), Source: "claude",
			EmbedModel: "fixture", Chunks: chunks}, false); err != nil {
			t.Fatal(err)
		}
	}
	// The competitor wins on meaning and BM25. The exact session also has a
	// scattered chunk, which must not stand in for the one with the path.
	add("scattered", store.Chunk{Text: scattered, Embedding: near})
	add("exact", store.Chunk{Text: scattered, Embedding: far}, store.Chunk{Text: exact, Embedding: far})
	for _, args := range [][]string{
		{"local/bin/helper"}, {"local/bin/helper", "--mode", "lexical"}, {"local/bin/helper", "--all"},
		{`"local bin helper"`}, {"eventually local/bin/helper"},
	} {
		out, notes, code := recallCLI(t, args...)
		hits := readJSON[[]search.Result](t, out)
		if code != 0 || len(hits) == 0 || hits[0].SessionID != "exact" || !strings.Contains(hits[0].Snippet, "~/.local/bin/helper") {
			t.Errorf("%v: want the session and chunk with the path first: %d, %s\n%s", args, code, out, notes)
		}
	}
}

func TestEmojiInQueryDoesNotBlockMatches(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	st := fixtureStore(t)
	if err := st.ReplaceFile(store.FileUpdate{Path: claudeTranscript(t, "s", claudeUser("s", "s")), Source: "claude",
		Chunks: []store.Chunk{{Source: "claude", SessionID: "s", Text: "the webhook handler needs a retry"}}}, false); err != nil {
		t.Fatal(err)
	}
	for _, query := range []string{"webhook ❤️", "webhook ❤️ retry", "❤️webhook\ufe0f retry", `"webhook ❤️ handler"`} {
		for _, flags := range [][]string{{"--all"}, {"--mode", "lexical"}} {
			out, notes, code := recallCLI(t, append([]string{query}, flags...)...)
			if hits := readJSON[[]search.Result](t, out); code != 0 || len(hits) != 1 {
				t.Errorf("%q %v: %d, %s\n%s", query, flags, code, out, notes)
			}
		}
	}
}

func TestSearchFindsSummariesCachedBeforeTheyWereIndexed(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CLAUDE_CODE_SESSION_ID", "")
	server := testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) })
	t.Setenv("OLLAMA_HOST", server.URL)
	st := fixtureStore(t)
	if err := st.SetMeta("embed_model", "fixture"); err != nil {
		t.Fatal(err)
	}
	db := rawIndexDB(t)
	for _, q := range []string{
		`DROP TRIGGER summaries_ai`, `DROP TRIGGER summaries_ad`, `DROP TRIGGER summaries_au`,
		`DROP TABLE summaries_fts`, `DELETE FROM meta WHERE key='summaries_fts_v1'`,
	} {
		if _, err := db.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	add := func(id, mode, summary string) string {
		t.Helper()
		path := claudeTranscript(t, id, claudeUser(id, "plain words"))
		if err := st.ReplaceFile(store.FileUpdate{Path: path, Source: "claude", EmbedModel: "fixture", Mode: mode,
			Chunks: []store.Chunk{{Source: "claude", SessionID: id, Text: "plain words"}}}, false); err != nil {
			t.Fatal(err)
		}
		if err := st.UpsertSession(store.SessionRow{Path: path, Source: "claude", SessionID: id, Mode: mode}); err != nil {
			t.Fatal(err)
		}
		if err := st.SetSummary("claude", id, 1, "m", summary, 1); err != nil {
			t.Fatal(err)
		}
		return path
	}
	padding := strings.Repeat("unrelated prose about gardens ", 45)
	add("summarized", "interactive", "Gist: "+padding+"migrating the hollyhock scheduler")
	add("headless", "exec", "Gist: hollyhock scheduler")
	if err := os.Remove(add("deleted", "interactive", "Gist: hollyhock scheduler")); err != nil {
		t.Fatal(err)
	}

	check := func(query, snippet string, want ...string) {
		t.Helper()
		for _, flags := range [][]string{{"--mode", "lexical"}, {"--mode", "hybrid"}, {"--all"}} {
			out, notes, code := recallCLI(t, append([]string{query}, flags...)...)
			hits := readJSON[[]search.Result](t, out)
			var got []string
			for _, hit := range hits {
				got = append(got, hit.SessionID)
			}
			if code != 0 || !slices.Equal(got, want) {
				t.Errorf("%s %v: code %d, sessions %v, want %v\n%s", query, flags, code, got, want, notes)
			} else if len(hits) > 0 && (hits[0].Role != "summary" || !strings.Contains(hits[0].Snippet, snippet)) {
				t.Errorf("%s %v: role %q, snippet %q", query, flags, hits[0].Role, hits[0].Snippet)
			}
		}
	}
	check("hollyhock schedulers", "hollyhock scheduler", "summarized")
	if err := st.SetSummary("claude", "summarized", 2, "m", "Gist: retired the foxglove importer", 2); err != nil {
		t.Fatal(err)
	}
	check("hollyhock schedulers", "")
	check("foxglove importer", "foxglove importer", "summarized")
}

func TestSinceKeepsEarlierMessagesOfActiveSessions(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OLLAMA_HOST", testOllama(t, func(_ string, texts []string) [][]float32 { return makeVectors(texts) }).URL)
	at := func(id, day, text string) string {
		return strings.Replace(claudeUser(id, text), "2026-12-02T", "2026-12-"+day+"T", 1)
	}
	toolCall := `{"type":"assistant","sessionId":"tools","timestamp":"2026-12-22T17:00:00Z","message":{"role":"assistant","content":[{"type":"tool_use","name":"Bash"}]}}` + "\n"
	early, late := time.Date(2026, 12, 10, 18, 0, 0, 0, time.UTC), time.Date(2026, 12, 22, 18, 0, 0, 0, time.UTC)
	for _, f := range []struct {
		id, content string
		modified    time.Time
	}{
		// A recent message counts even if a restore reset the file's time.
		{"long", at("long", "10", "quartz") + at("long", "22", "basalt"), early},
		// So does recent activity with no searchable text.
		{"tools", at("tools", "10", "quartz basalt") + toolCall, early},
		{"old", at("old", "10", "quartz basalt"), early},
		// Copying an old transcript doesn't make it recent.
		{"copied", at("copied", "10", "quartz basalt"), late},
		// Without recorded times, the file's own time is all there is.
		{"untimed", strings.Replace(claudeUser("untimed", "quartz basalt"), "2026-12-02T17:00:00Z", "", 1), late},
	} {
		if err := os.Chtimes(claudeTranscript(t, f.id, f.content), f.modified, f.modified); err != nil {
			t.Fatal(err)
		}
	}
	if out, notes, code := runRecall(t, "index"); code != 0 {
		t.Fatalf("index: %s\n%s", out, notes)
	}
	st := fixtureStore(t)
	for _, id := range []string{"long", "tools", "old", "copied", "untimed"} {
		if err := st.SetSummary("claude", id, 1, "m", "Gist: the gneiss survey", 1); err != nil {
			t.Fatal(err)
		}
	}
	for _, args := range [][]string{
		{"quartz", "--mode", "lexical"}, {"quartz", "--mode", "semantic"}, {"quartz"}, {"quartz basalt", "--all"},
		{"gneiss", "--mode", "lexical"}, {"gneiss", "--all"}, {"list"}, // summaries and list agree with messages
	} {
		out, notes, code := runRecall(t, append(args, "--since", "2026-12-20")...)
		var ids []string
		for _, hit := range readJSON[[]search.Result](t, out) {
			ids = append(ids, hit.SessionID)
		}
		slices.Sort(ids)
		if code != 0 || !slices.Equal(ids, []string{"long", "tools", "untimed"}) {
			t.Errorf("%v: code %d, sessions %v\n%s", args, code, ids, notes)
		}
	}
}
