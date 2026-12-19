package search

import (
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/ramsrib/recall-cli/internal/store"
)

func TestBuildLexicalQueries(t *testing.T) {
	for _, tc := range []struct{ query, phrases, strict, relaxed string }{
		{"", "", "", ""},
		{`?! "" --`, "", "", ""},
		{"❤️ \u0301", "", "", ""},
		{"webhook ❤️", "", "", `"webhook"`},
		{"lavender", "", "", `"lavender"`},
		{"the webhook retry", "", `"webhook" AND "retry"`, `"webhook" OR "retry"`},
		{`"looks like a fallback"`, `"looks like a fallback"`, `"looks like a fallback"`, `"looks like a fallback"`},
		{`fix "acme-worker-dlq-not-empty"`, `"acme worker dlq not empty"`,
			`"fix" AND "acme worker dlq not empty"`, `"fix" OR "acme worker dlq not empty"`},
		{"local/bin/helper", `"local bin helper"`,
			`("local bin helper" OR ("local" AND "bin" AND "helper"))`,
			`"local bin helper" OR "local" OR "bin" OR "helper"`},
		{"docs/guides/deploy-checklist/GUIDE.md", `"docs guides deploy checklist GUIDE md"`,
			`("docs guides deploy checklist GUIDE md" OR ("docs" AND "guides" AND "deploy" AND "checklist" AND "GUIDE" AND "md"))`,
			`"docs guides deploy checklist GUIDE md" OR "docs" OR "guides" OR "deploy" OR "checklist" OR "GUIDE" OR "md"`},
		{"retry_policy_config", `"retry policy config"`, `("retry policy config" OR ("retry" AND "policy" AND "config"))`,
			`"retry policy config" OR "retry" OR "policy" OR "config"`},
		{"notify=false", `"notify false"`, `("notify false" OR ("notify" AND "false"))`, `"notify false" OR "notify" OR "false"`},
		{"E-104", `"E 104"`, `("E 104" OR ("E" AND "104"))`, `"E 104" OR "104"`},
		{"why doesn't the user's index x update", "", `"user" AND "index" AND "update"`, `"user" OR "index" OR "update"`},
		{"to be or not to be", "", `"to" AND "be" AND "or" AND "not"`, `"to" OR "be" OR "or" OR "not"`},
		{"retry Retry", "", "", `"retry"`},
		{"web/desktop end-to-end follow-up", "", `("web desktop" OR ("web" AND "desktop")) AND ("end to end" OR ("end" AND "end")) AND ("follow up" OR ("follow" AND "up"))`,
			`"web desktop" OR "web" OR "desktop" OR "end to end" OR "end" OR "follow up" OR "follow" OR "up"`},
		{"fix ~/bin/helper", `"bin helper"`, `"fix" AND ("bin helper" OR ("bin" AND "helper"))`,
			`"fix" OR "bin helper" OR "bin" OR "helper"`},
	} {
		exact, strict, relaxed := buildLexicalQueries(tc.query)
		wantExact := ""
		if tc.phrases != "" {
			wantExact = "(" + tc.phrases + ") AND (" + tc.relaxed + ")"
		}
		if exact != wantExact || strict != tc.strict || relaxed != tc.relaxed {
			t.Errorf("%s:\n exact   %s\n want    %s\n strict  %s\n want    %s\n relaxed %s\n want    %s",
				tc.query, exact, wantExact, strict, tc.strict, relaxed, tc.relaxed)
		}
	}
}

func TestRequiredTerms(t *testing.T) {
	for query, want := range map[string][]string{
		`local/bin/helper "looks like a fallback" the`: {`"local"`, `"bin"`, `"helper"`, `"looks like a fallback"`, `"the"`},
		"E-104 e": {`"E"`, `"104"`},
		"...":     nil,
	} {
		if got := requiredTerms(query); !reflect.DeepEqual(got, want) {
			t.Errorf("%s = %v, want %v", query, got, want)
		}
	}
}

func TestMalformedQueriesNeverBreakFTSSyntax(t *testing.T) {
	st, err := store.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	for _, q := range []string{
		`"`, `""`, `"""`, `a"b`, `"open phrase`, `x "y" "z`, `“smart quotes” ok`, `AND OR NOT NEAR(a b)`, `title:x*`, `^a + {b} -c`,
		"nul\x00byte", "re\u0301sume\u0301", "日 本", "\u0301", "½ ²", "\xff\xfe", "🎉", "i/o", "to-do", strings.Repeat("a/b-c word ", 400),
	} {
		exact, strict, relaxed := buildLexicalQueries(q)
		for _, match := range append(requiredTerms(q), exact, strict, relaxed) {
			if match == "" {
				continue
			}
			if _, err := st.Lexical(match, store.Filter{}, 5); err != nil {
				t.Errorf("%.40q: %v in %.80s", q, err, match)
			}
		}
	}
}

func TestQuerySnippet(t *testing.T) {
	filler := strings.Repeat("plain filler prose goes here ", 30)
	long := filler + "the decoy retry came first. " + filler + "then this Looks like a\n fallback for retry limits. " + filler
	for _, tc := range []struct{ name, text, query, want string }{
		{"quoted phrase beats an earlier word", long, `retry "looks like a fallback"`, "Looks like a fallback for retry"},
		{"most distinct terms win", long, "retry limits fallback", "fallback for retry limits"},
		{"path", filler + "see ~/.local/bin/helper now " + filler, "local/bin/helper", "~/.local/bin/helper"},
		{"stemmed form", filler + "we kept renaming it " + filler, "rename", "renaming"},
		{"shorter form", filler + "one upgrade left " + filler, "upgrades", "upgrade"},
		{"verbatim beats a shared stem", filler + "a contest " + filler + "the content " + filler, "content", "the content"},
		{"match at the very end", filler + "zinnia", "zinnia", "zinnia"},
	} {
		got := querySnippet(tc.text, tc.query, 220)
		body := strings.Trim(got, "…")
		if !strings.Contains(got, tc.want) || !strings.HasPrefix(got, "…") || len([]rune(body)) > 220 {
			t.Errorf("%s: %q", tc.name, got)
		}
		words := " " + strings.Join(strings.Fields(tc.text), " ") + " "
		if !strings.Contains(words, " "+body+" ") {
			t.Errorf("%s: cut inside a word: %q", tc.name, got)
		}
	}

	if got := querySnippet("short \n\n text", "absent", 220); got != "short text" {
		t.Errorf("short text = %q", got)
	}
	if got := querySnippet(long, "absent", 220); !strings.HasPrefix(got, "plain filler") || !strings.HasSuffix(got, "…") || len([]rune(got)) > 221 {
		t.Errorf("no match should show the start: %q", got)
	}
	if got := querySnippet(strings.Repeat("é", 900), "absent", 220); got != strings.Repeat("é", 220)+"…" {
		t.Errorf("unbroken text = %q", got)
	}
}
