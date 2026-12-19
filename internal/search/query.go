package search

import (
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ramsrib/recall-cli/internal/store"
)

var stopwords = func() map[string]bool {
	m := map[string]bool{}
	for _, w := range strings.Fields(`
		a an the and or but in on at to for of with by from as is are was were be
		been being it its this that these those i we you he she they my our your
		do does did not no so if how what why when where who which can could would
		should will just about into than then there their them have has had
		don doesn didn isn aren wasn weren wouldn couldn shouldn hasn haven hadn
		ll ve re`) { // the last two lines are what splitting a contraction leaves
		m[w] = true
	}
	return m
}()

// clause is one unit of a query: a quoted phrase, a plain word, or a word that
// punctuation splits into several tokens, such as a path or an identifier.
type clause struct {
	tokens     []string
	quoted     bool
	identifier bool // reads as a path, code name or ID rather than as prose
}

// parseQuery splits a free-text query into clauses. Tokens hold only letters,
// digits and combining marks, so no query can produce invalid FTS5 syntax.
func parseQuery(q string) []clause {
	q = strings.NewReplacer("“", `"`, "”", `"`).Replace(q)
	var clauses []clause
	segments := strings.Split(q, `"`)
	for i, segment := range segments {
		// Odd segments are inside quotes, unless the last quote is unmatched.
		if i%2 == 1 && i < len(segments)-1 {
			if tokens := tokenTexts(segment); len(tokens) > 0 {
				clauses = append(clauses, clause{tokens: tokens, quoted: true})
			}
			continue
		}
		for _, word := range strings.FieldsFunc(segment, func(r rune) bool {
			return unicode.IsSpace(r) || r == '\'' || r == '’'
		}) {
			tokens := tokenTexts(word)
			if len(tokens) == 0 {
				continue
			}
			c := clause{tokens: tokens}
			c.identifier = len(tokens) > 1 && looksLikeIdentifier(word, c.words())
			clauses = append(clauses, c)
		}
	}
	return clauses
}

// looksLikeIdentifier tells a path, code name or ID from hyphenated or slashed
// prose such as follow-up, web/desktop or end-to-end. Exact identifier matches
// outrank everything else, so prose must not qualify.
func looksLikeIdentifier(word string, words []string) bool {
	if len(words) == 0 {
		return false
	}
	var distinct termSet
	for _, w := range words {
		distinct.add(w)
	}
	inner := strings.TrimFunc(word, func(r rune) bool { return !isTokenRune(r) })
	return len(distinct.terms) > 2 || strings.ContainsAny(word[:1], "/~") ||
		strings.ContainsAny(inner, `\_.=:`) || strings.ContainsFunc(inner, unicode.IsDigit)
}

// contentClauses drops stopwords and stray single letters, unless the query
// has nothing else. The bool reports whether anything but those remains.
func contentClauses(q string) ([]clause, bool) {
	all := parseQuery(q)
	var content []clause
	for _, c := range all {
		if c.quoted || len(c.tokens) > 1 || isContent(c.tokens[0]) {
			content = append(content, c)
		}
	}
	if len(content) == 0 {
		return all, false
	}
	return content, true
}

func isContent(token string) bool {
	return !stopwords[strings.ToLower(token)] && !isLetter(token)
}

// isLetter reports a lone ASCII letter. A lone digit or CJK character means
// something on its own.
func isLetter(token string) bool {
	return len(token) == 1 && token[0] >= 'A'
}

func (c clause) phrase() string { return `"` + strings.Join(c.tokens, " ") + `"` }

// words are the clause's tokens worth matching one by one.
func (c clause) words() []string {
	var out []string
	for _, t := range c.tokens {
		if isContent(t) {
			out = append(out, t)
		}
	}
	return out
}

// strict matches a chunk containing the whole clause. A split word also matches
// when its parts are apart, and scores higher when they are together.
func (c clause) strict() string {
	if c.quoted || len(c.tokens) == 1 || len(c.words()) == 0 {
		return c.phrase()
	}
	var parts []string
	for _, t := range c.tokens {
		if !stopwords[strings.ToLower(t)] {
			parts = append(parts, `"`+t+`"`)
		}
	}
	return "(" + c.phrase() + " OR (" + strings.Join(parts, " AND ") + "))"
}

// buildLexicalQueries turns a query into FTS5 MATCH expressions. exact requires
// a quoted phrase or identifier in one piece, and is empty when the query has
// none. strict requires every concept, and is empty when there is only one.
// relaxed accepts any of them, and is empty when the query has no searchable text.
func buildLexicalQueries(q string) (exact, strict, relaxed string) {
	clauses, _ := contentClauses(q)
	var verbatim, all, anyOf termSet
	multiple := false
	for _, c := range clauses {
		if c.quoted || c.identifier {
			verbatim.add(c.phrase())
		}
		all.add(c.strict())
		anyOf.add(c.phrase())
		multiple = multiple || c.quoted || len(c.tokens) > 1
		if !c.quoted && len(c.tokens) > 1 {
			for _, w := range c.words() {
				anyOf.add(`"` + w + `"`)
			}
		}
	}
	if multiple || len(all.terms) > 1 {
		strict = strings.Join(all.terms, " AND ")
	}
	relaxed = strings.Join(anyOf.terms, " OR ")
	if len(verbatim.terms) > 0 {
		// The relaxed half is always true here. It makes BM25 count the rest of
		// the query when ranking exact hits against each other.
		exact = "(" + strings.Join(verbatim.terms, " OR ") + ") AND (" + relaxed + ")"
	}
	return exact, strict, relaxed
}

// exactPhrases returns the lowercased token sequences of every quoted phrase
// and identifier in q, for literal verification against Porter-stemmed FTS hits.
func exactPhrases(q string) [][]string {
	clauses, _ := contentClauses(q)
	var out [][]string
	for _, c := range clauses {
		if c.quoted || c.identifier {
			out = append(out, lowerAll(c.tokens))
		}
	}
	return out
}

func hasLiteralExact(r *store.Row, phrases [][]string) bool {
	if len(phrases) == 0 {
		return false
	}
	for _, field := range []string{r.Title, r.Project, r.Text} {
		if field == "" {
			continue
		}
		toks := tokenize([]rune(field))
		for i := range toks {
			for _, p := range phrases {
				if phraseAt(toks, i, p) {
					return true
				}
			}
		}
	}
	return false
}

// requiredTerms lists the FTS5 phrases a session must contain for --all:
// each quoted phrase, and every token outside quotes.
func requiredTerms(q string) []string {
	var out termSet
	for _, c := range parseQuery(q) {
		if c.quoted {
			out.add(c.phrase())
			continue
		}
		for _, t := range c.tokens {
			out.add(`"` + t + `"`)
		}
	}
	return out.terms
}

// splitWordPhrases lists, as FTS5 phrases, the unquoted words that requiredTerms
// splits into several tokens.
func splitWordPhrases(q string) []string {
	var out termSet
	for _, c := range parseQuery(q) {
		if !c.quoted && len(c.tokens) > 1 {
			out.add(c.phrase())
		}
	}
	return out.terms
}

// termSet keeps the first of each term, ignoring case as FTS5 does.
type termSet struct {
	terms []string
	seen  map[string]bool
}

func (s *termSet) add(term string) {
	key := strings.ToLower(term)
	if s.seen[key] {
		return
	}
	if s.seen == nil {
		s.seen = map[string]bool{}
	}
	s.seen[key] = true
	s.terms = append(s.terms, term)
}

// --- tokens -----------------------------------------------------------------

// token is a lowercase word and its rune offsets in the text it came from.
type token struct {
	text       string
	start, end int
}

// isTokenRune follows FTS5's unicode61: letters and numbers form tokens, and
// combining marks stay inside them.
func isTokenRune(r rune) bool {
	if r < utf8.RuneSelf {
		return r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9'
	}
	return unicode.IsLetter(r) || unicode.IsNumber(r) || unicode.Is(unicode.Mn, r)
}

func tokenTexts(s string) []string {
	runes := []rune(s)
	var out []string
	for _, span := range tokenSpans(runes) {
		out = append(out, string(runes[span[0]:span[1]]))
	}
	return out
}

func tokenize(runes []rune) []token {
	var out []token
	for _, span := range tokenSpans(runes) {
		out = append(out, token{strings.ToLower(string(runes[span[0]:span[1]])), span[0], span[1]})
	}
	return out
}

// tokenSpans returns the [start, end) of each token. A token starts at a letter
// or number: FTS5 has no token for a lone mark, such as the variation selector
// in an emoji, so requiring one would match nothing.
func tokenSpans(runes []rune) [][2]int {
	var out [][2]int
	for i := 0; i < len(runes); {
		if !isTokenRune(runes[i]) || unicode.Is(unicode.Mn, runes[i]) {
			i++
			continue
		}
		start := i
		for i < len(runes) && isTokenRune(runes[i]) {
			i++
		}
		out = append(out, [2]int{start, i})
	}
	return out
}

func phraseAt(tokens []token, i int, phrase []string) bool {
	if i+len(phrase) > len(tokens) {
		return false
	}
	for j, want := range phrase {
		if tokens[i+j].text != want {
			return false
		}
	}
	return true
}

func lowerAll(tokens []string) []string {
	out := make([]string, len(tokens))
	for i, t := range tokens {
		out[i] = strings.ToLower(t)
	}
	return out
}
