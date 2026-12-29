# recall — design

A local-first CLI that indexes **Claude Code**, **Codex**, and **Google Antigravity**
sessions and searches them with **hybrid (semantic + full-text)** ranking.

Indexing and search run on-machine with the default local Ollama. The text index and
lexical search work with Ollama offline. Two settings can send transcript content
off the machine:

- `recall summary` pipes transcript text (capped at 48k runes) into `codex exec --ephemeral`, which
  is network-backed. It is the only command that does.
- `OLLAMA_HOST` is a plain env var; pointing it at a remote Ollama sends every chunk and
  query to that server.

Both are documented in the README's *Privacy & network behavior* section. The design
below concerns the local path.

> Eight commands: `index`, `<query>`, `log`, `list`,
> `pin`, `unpin`, `summary`, `resume` (see `main.go`).

---

## Why this exists

Claude Code and Codex write sessions to disk as JSONL. Antigravity keeps conversation
metadata and searchable text in SQLite. That history is a goldmine
("how did I fix the pyexpat linking?", "what was that turbopuffer tradeoff I reasoned through?")
but there's no way to search across it. `recall` indexes all three tools into one store and answers
natural-language or keyword queries from the terminal.

---

## Decisions (and the alternatives we rejected)

| Decision | Choice | Why / what we rejected |
|---|---|---|
| Language | **Go** | Single binary, instant cold start (agents invoke it), no venv. |
| SQLite driver | **`modernc.org/sqlite`** (pure Go) | cgo-free → trivial cross-compile + small static binary. Rejected `mattn` (cgo). |
| Store | **SQLite** (one `index.db`) | One file; trivial per-file delete/replace for incremental reindex; FTS5 built in. |
| — vs LanceDB | rejected | No first-class Go SDK; embedding it = DIY Rust FFI. Its scale/hybrid wins don't apply at ~80k vectors. |
| — vs DuckDB | rejected | cgo + fat binary; FTS index is a *snapshot* (must rebuild on change) — fights incremental indexing; HNSW persistence experimental. OLAP engine, our workload is point lookup. |
| — vs turbopuffer | rejected | Cloud. Would ship private session content off-machine; solves a million-vector scale problem we don't have. |
| Vector search | **brute-force cosine in Go** | ~80k vectors × 1024d → well under 100ms. No ANN index needed; avoids `sqlite-vec` (cgo). |
| Full-text | **SQLite FTS5** (BM25) | Built into modernc; auto-updates via triggers (incremental-friendly). |
| Hybrid merge | **Reciprocal Rank Fusion (RRF)** | Standard way to blend the two ranked lists; ~15 lines, no single-score magic. |
| Embeddings | **Ollama `embeddinggemma`** (768d, local) | Default for new indexes since 2026-12: beat `qwen3-embedding:0.6b` and `qwen3-embedding:4b@1024/@512` on our 58-query hybrid eval at smaller DB size and ~3× faster indexing — see [`docs/embedding-models.md`](./docs/embedding-models.md). Existing indexes inherit their recorded model automatically; `qwen3-embedding:*` and `bge-m3` remain available via `--model`. Dim is dynamic (and supports `NAME@DIM` Matryoshka specs). |

### When these choices would flip
- Move to Python/TS/Rust, or grow to millions of chunks → **LanceDB** (native hybrid + rerankers).
- Want analytics over history + accept cgo → **DuckDB**.
- Multi-user / huge shared corpus → **turbopuffer**.

---

## Data sources

Claude Code and Codex write append-only JSONL (Codex compresses older rollouts with zstd);
Antigravity keeps metadata and searchable FTS text in SQLite. All three normalize to one
`Record` shape.

### Claude Code
- Path: `~/.claude/projects/<encoded-cwd>/<session-uuid>.jsonl` (the folder name is the
  working dir with `/`→`-`). We do **not** decode that folder name: `Record.Project` is
  each message's own `cwd` field, read straight from the record (`claude.go`). A
  transcript with no messages therefore yields no project at all — we never fall back to
  deriving it from the path.
- Records of interest:
  - `user` / `assistant` — the conversation. `user.message.content` is a string or a list
    of blocks; `assistant.message.content` is a list of blocks (`text`, `thinking`,
    `tool_use`).
  - **Only `text` and `thinking` blocks are indexed.** `tool_use` and `tool_result` are
    explicitly skipped (`extractClaudeContent`), so the index covers the conversation, not
    the command output. Assistant reasoning *is* searchable; tool output is not.
  - `custom-title` (`customTitle`, from `/rename`) and `ai-title` (`aiTitle`) supply an
    explicit session title; `agent-name` (`agentName`) fills in when no explicit title is
    set. The registry derives a title from the first real user prompt otherwise.
  - Every record has `timestamp`, `sessionId`, `cwd`, `gitBranch`.
- Sub-agent transcripts (`<session-id>/subagents/agent-*.jsonl`) and `*.mentes.jsonl`
  sidecars are skipped.

### Codex
- Paths include `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl` and
  `~/.codex/archived_sessions/rollout-*.jsonl`, plus their `.jsonl.zst` variants.
  Readers stream-decode zstd, with cursor offsets and hashes measured over the decoded JSONL.
  Discovery prefers the plain rollout when both versions exist side by side. `*.mentes.jsonl`
  sidecars are excluded.
- First `session_meta.payload` → `cwd`, `timestamp`, `id`. Forked rollouts carry a second
  `session_meta` for the parent thread, which is ignored so the fork keeps its own ID.
- `response_item.payload` where `payload.type == "message"` → `role` (user/assistant/...) and
  `content` = list of `{type: input_text|output_text|..., text}` blocks, using each line's
  own top-level `timestamp` (falling back to `session_meta.timestamp` if absent).
- Subagent threads (`thread_source == "subagent"` or object `source.subagent`) and
  `codex_exec` runs are classified as `mode = "exec"` (hidden by default).
- Other line types, including `world_state` and `token_usage_record`, are skipped.
- `logs_2.sqlite` is TRACE diagnostics — **ignored**.
- Legacy pre-2025 `.json` (non-`.jsonl`) sessions — skipped for v1.

### Antigravity (`agy`)
- Paths: `~/.gemini/antigravity-cli/conversation_summaries.db` and
  `~/.gemini/antigravity/conversation_summaries.db` (plus `history.jsonl` beside each).
- Read via consistent temporary snapshots (`agy.go`). Subagent rows
  (`parent_conversation_id <> ''` or `nesting_depth > 0`) are classified as `mode = "exec"`.

All three adapters normalize to one record:

```
Record { Source, SessionID, Project, Title, Timestamp, Role, Text }
```

---

## Store schema (`~/.config/recall/index.db`)

Opened with `_txlock=immediate`, `busy_timeout=5000`, `journal_mode=WAL`,
`synchronous=NORMAL`, and `SetMaxOpenConns(1)`. Directory permissions default to `0700`
and DB/lock files to `0600`. Authoritative source: `internal/store/schema.go`.

```sql
CREATE TABLE meta (               -- key/value; holds embed_model = the index's
  key   TEXT PRIMARY KEY,         -- current model, i.e. the default a query embeds with
  value TEXT
);

CREATE TABLE files (              -- the freshness manifest
  path        TEXT PRIMARY KEY,   -- transcript file, agy locator, or memory note
  source      TEXT NOT NULL,      -- 'claude' | 'codex' | 'agy' | 'memory'
  mtime_ns    INTEGER NOT NULL,   -- stat mtime in unix nanos or agy revision
  size        INTEGER NOT NULL,
  indexed_at  INTEGER NOT NULL,
  embed_model TEXT,               -- model shared by all chunks, empty when incomplete
  cursor      TEXT,               -- JSON: where the last parse stopped + parse_version
  mode        TEXT NOT NULL DEFAULT 'interactive'  -- 'interactive' | 'exec'
);
-- idx_files_mode_model, idx_interactive_files_model

CREATE TABLE chunks (             -- the search index (a derived artifact)
  id          INTEGER PRIMARY KEY,
  file_path   TEXT NOT NULL,      -- FK → files.path (manual cascade on reindex)
  source      TEXT NOT NULL,
  session_id  TEXT,
  project     TEXT,
  title       TEXT,
  ts          INTEGER,            -- unix seconds
  role        TEXT,
  text        TEXT NOT NULL,      -- cleaned transcript or memory text
  embedding   BLOB,               -- float32 little-endian, NULL while pending
  embed_model TEXT                -- chunk's model, empty without a vector
);                                -- semantic candidates use this column
-- idx_chunks_file, idx_chunks_source, idx_chunks_ts, idx_chunks_model, idx_chunks_file_model

CREATE VIRTUAL TABLE chunks_fts USING fts5(
  title, project, text,
  content='chunks', content_rowid='id',
  tokenize='porter unicode61');
-- + insert/delete/update triggers to keep chunks_fts in sync (non-blocking upgrade)

CREATE TABLE sessions (           -- the listing registry: one row per session FILE.
  path       TEXT PRIMARY KEY,    -- Separate from `chunks` so `recall list` reflects
  source     TEXT NOT NULL,       -- new sessions without a reindex; refreshed from disk
  session_id TEXT NOT NULL,       -- with (mtime_ns, size) as the cache key, so unchanged
  project    TEXT,                -- files cost only a stat.
  title      TEXT,
  first_ts   INTEGER,
  last_ts    INTEGER,             -- last recorded event (mtime if none has a time)
  msg_count  INTEGER,
  mode       TEXT,                -- 'interactive' | 'exec'
  mtime_ns   INTEGER NOT NULL,
  size       INTEGER NOT NULL,
  title_version INTEGER NOT NULL DEFAULT 0  -- invalidates older registry titles
);                                -- idx_sessions_sid, idx_sessions_last

CREATE TABLE pins (               -- pinned sessions (manager UX)
  source     TEXT NOT NULL,
  session_id TEXT NOT NULL,
  pinned_at  INTEGER NOT NULL,    -- drives most-recently-pinned-first ordering
  PRIMARY KEY(source, session_id)
);

CREATE TABLE summaries (          -- `recall summary` output, cached per session
  source        TEXT NOT NULL,
  session_id    TEXT NOT NULL,
  file_mtime_ns INTEGER NOT NULL, -- transcript mtime or agy revision
  model         TEXT,
  summary       TEXT NOT NULL,
  created_at    INTEGER NOT NULL,
  PRIMARY KEY(source, session_id)
);
CREATE VIRTUAL TABLE summaries_fts USING fts5(
  summary, content='summaries', content_rowid='rowid',
  tokenize='porter unicode61');
-- + insert/delete/update triggers to keep summaries_fts in sync

CREATE TABLE queries (            -- query log: every search is recorded here
  id           INTEGER PRIMARY KEY,
  ts           INTEGER NOT NULL,  -- when it ran (unix seconds)
  query        TEXT NOT NULL,
  mode         TEXT NOT NULL,     -- hybrid|semantic|lexical|all
  source TEXT, project TEXT, since INTEGER, lim INTEGER,   -- the filters used
  model        TEXT,              -- embedding model ('' for lexical/all)
  n_results    INTEGER NOT NULL,
  top_sessions TEXT,              -- JSON ["source/session_id", …], best first
  duration_ms  INTEGER
);                                -- idx_queries_ts

CREATE TABLE index_runs (         -- run log: every `recall index` is recorded here
  id           INTEGER PRIMARY KEY,
  started_at   INTEGER NOT NULL,  -- unix seconds
  duration_ms  INTEGER NOT NULL,
  embed_ms     INTEGER NOT NULL,  -- of which waiting on the embedder
  status       TEXT NOT NULL,     -- running|ok|error|interrupted|locked
  error        TEXT,
  model TEXT NOT NULL, host TEXT NOT NULL,   -- what embedded, and where
  interactive  INTEGER NOT NULL,  -- 1 if stderr was a terminal
  n_new, n_appended, n_changed, n_remodeled, n_skipped, n_deleted INTEGER NOT NULL,
  chunks       INTEGER NOT NULL,  -- chunks embedded this run
  files        TEXT,              -- JSON: up to 10 slowest files {path, how, chunks, ms, embed_ms}
  text_completed_at INTEGER,      -- when pass 1 finished
  pending_chunks INTEGER NOT NULL DEFAULT 0,
  embed_error TEXT NOT NULL DEFAULT '',
  credential_free INTEGER NOT NULL DEFAULT 0 -- 1 if written by a version that keeps credentials out
);                                -- idx_index_runs_started
```

### What recall creates vs. mirrors

`chunks` / `chunks_fts` / `files` / `sessions` are **derived**: delete them and a reindex
rebuilds them from the transcripts on disk. But recall does create data that exists
nowhere else, and it all lives in this same DB:

- **`queries`** — your search history (below).
- **`summaries`** — genuinely new content, generated by a model, not a copy of anything.
- **`pins`** — your annotations.
- **`meta`** — the index's current embedding model.

So "recall only mirrors what's already on disk" is *false*. `rm -rf ~/.config/recall`
deletes all of it. Antigravity database snapshots are temporary, and Ctrl-C or SIGTERM
removes them too. Note also that `chunks`
holds transcript text **verbatim** — the DB is as sensitive as the transcripts it indexes.

The **query log** is written best-effort after every search — non-optional, but a logging
error only warns and never fails the search. It exists to power future work: real-usage
eval sets (vs. synthetic queries — see
[`docs/evaluating-embeddings-101.md`](./docs/evaluating-embeddings-101.md)), query
analytics, and "what did I search for" history. Inspect with `recall log`; clear with
`sqlite3 ~/.config/recall/index.db 'DELETE FROM queries'`.

---

## `recall index` — incremental across sources

**Pass 1 writes text.** Discover sessions and curated memory notes and compare each freshness
stamp (and `parse_version`) with the manifest. Read new or changed text, strip injected harness
boilerplate (`internal/adapter/clean.go`), pair short adjacent user turns (`<=120` runes) with
the next assistant reply, split long messages at clean boundaries into 1,600-rune chunks with
160-rune word-aligned overlap (`internal/index/chunk.go`), and append or replace the chunks in a
transaction per file. The transaction reserves the SQLite writer before reading vectors or
checking an append cursor. For an already indexed file, the lookup uses its path index and
fetches vectors for incoming texts whose bytes match exactly, including embedded NULs. Each keeps
its model label ("Vector reuse" below). Other new chunks have a NULL vector and an empty model.
Insert, delete, and update triggers keep multi-column Porter `chunks_fts` up to date. Prune
missing files (skipping any source whose directory scan encountered a non-`ENOENT` error so
unreadable roots never wipe indexed vectors; the other sources still update and the run exits
nonzero), refresh `sessions` (excluding `memory`), sync
`files.mode` from `sessions`, and checkpoint text completion in the run history before embedding.
A pass that could not scan a source or read a transcript still updates and embeds the rest, but
exits nonzero without a completion time, so searches keep warning that the index is out of date.

**Text-processing version.** `currentParseVersion = 3` (`internal/index`) names the cleaning,
timestamp, Codex fork metadata, and chunking rules (v2 was Codex-only fork/timestamp repair; v3
covers all sources). Bump it whenever those rules change so unchanged files re-parse once while
reusing vectors for unchanged chunks. `sessionTitleVersion = 4` (`internal/store/sessions.go`)
does the same for cached titles, modes and activity times in `sessions`.

**Vector reuse.** A chunk holds one vector, so when a text repeats in a file, its copies can be on
different models: a switch interrupted between batches leaves some on the new model and some on
the old. Unchanged and appended files keep their rows and so every vector. When a rewrite or a
`.jsonl` to `.jsonl.zst` compression replaces the rows, each model that has a vector for a text
gets one of its new copies: the current default model first (search still uses it if a switch
fails), then the others in file order. Further copies, and copies added by an append, take the
first of those vectors. So a model loses its vector for a text only if the new file has fewer
copies of that text than there are models, and the default model is the last to lose it. This
matters most for exec sessions, which a switch back does not embed again without `--embed-exec`.

**Pass 2 writes embeddings.** Read interactive chunks (`files.mode <> 'exec'`, or all files with
`--embed-exec`) that lack a vector for the selected model in batches of up to 64. Update
embedding and model columns in place so chunk IDs and FTS stay intact. A file's model changes to
the target model in the same transaction as the last pending batch. If Ollama is unreachable, the
run records the connection error and pending count and exits 0. Invalid
model specs fail before any indexing; invalid host configuration and embedder errors leave text and
completed batches in place and make the command exit nonzero.

**Current and requested model.** `meta.embed_model` is the model searches use. It changes in the
transaction that saves the new model's first batch, or, if nothing is pending, only when the index
already holds a vector from that model. Until then the switch is a request in
`meta.requested_embed_model`, which a run without an explicit model prefers:

| What happened to the switch | Current model | Request |
|---|---|---|
| First batch saved | new | cleared |
| Ollama unreachable, or the run interrupted before a batch | old | kept, and the next plain run continues |
| Nothing to embed (empty index, or only exec sessions without `--embed-exec`) | old | kept until there is |
| Embedding failed (missing model, bad host, server error) | old | cleared, and the run exits 1 |
| A run asks for the current model again | old | cleared |

The first index follows the same rule with no old model. Until it has vectors, searches use the
model the next run would.

Older versions recorded a model before it had returned a vector, so a mistyped or missing one could
replace a working one. A model recorded by the rule above is also written to
`meta.embed_model_proven`. Without that, a recorded model that has no vectors gives way to the one
with the most, for searches and index runs alike. If the index has no vectors at all, the recorded
model counts as a request: the next plain run tries it once, and forgets it if that fails. A proven model stays current even if it loses all
its vectors, for example when its sessions are deleted.

**Embedding scope.** Exec sessions are embedded only on request. `--embed-exec` is saved as
`meta."embed_exec:<model>"` and stands until no chunk of any session waits for that model, however
many runs that takes, so a plain `recall index` finishes what an outage, an interruption or a failed
batch left. After that, exec sessions are opt-in again. `--embed-exec=false` withdraws the request.
Only the current and the requested model can have one: it goes when a switch is cancelled or when
another model becomes current.

**Changed vector size.** A model can return another size under the same name, after an update for
example. Search leaves stored vectors of a different size out of the ranking, says so on stderr,
and leaves a note with the model's name: `meta.embed_dims_changed` for interactive sessions and
`meta.embed_exec_dims_changed` for exec ones. The next index run that embeds those sessions first
embeds one short text to check the size, then removes the vectors that don't match and embeds their
chunks again. A run that embeds new text and sees the change does the same. A run removes only
vectors that it is going to replace: a plain one leaves those of exec sessions and their note for a
run with `--embed-exec`, which the hint then names. Vectors are removed only after the model has
answered in that run, so an outage or a search against another server costs nothing.

**Antigravity (`agy`).** The adapter reads `conversation_summaries.db` from
`~/.gemini/antigravity-cli` and `~/.gemini/antigravity`. It copies each database and any
WAL/SHM sidecars to a private temporary directory and opens the copy with the existing
pure-Go SQLite driver. If the live files change during the copy, recall retries the
snapshot. The adapter reads titles and timestamps from the summary rows, takes the
first local file URI as the workspace, and reads user and agent text from FTS.
Prompts linked by conversation ID in `history.jsonl` add those that FTS lacks
and can fill in missing workspace and timestamp metadata.

Each conversation uses a `conversation_summaries.db#<conversation-id>` locator and
a revision derived from its own summary and FTS metadata, associated history, and `AgyParseVersion`.
A revision change replaces only that conversation's chunks.

The desktop app can mirror a CLI conversation, and either copy can lack the replies, some
prompts or the newest activity. So a conversation in both databases is one session merged from
both: every text that either has; the newest title and workspace; the first and last activity
of any copy. FTS text, `history.jsonl` prompts and the two databases share no message IDs, so all of
them are merged the same way. Equal texts are paired up, as are lines that are part of a longer text,
since a row can hold several messages, unless their times show that they are separate turns. When in
doubt a text is kept twice rather than lost. A text without a pair goes between its paired neighbors.
Within that range prompts are placed by time (their own from `history.jsonl`, the last step of their
FTS row, or else the last update of the text or of the conversation), and replies stay with the
prompt they follow. These times are also the ones search results show. The locator names the CLI
database if the conversation is there, and any locator opens the merged session.

If one database can't be read, sessions from the other are still used and nothing of this source is
pruned. A session that was read from the unreadable database, alone or with the other, stays as it is
in the index and the registry until that can be read again, even if the other database now has a copy
under another locator. A saved summary of such a session isn't replaced either: `recall summary`
fails, and `--cached-only` still prints it. The scheduled index uses the same discovery path as a manual run.

**Live JSONL sessions use append cursors.** Transcripts are append-only, and the one a
session is writing changes between every pass; a long one runs to tens of MB and thousands of
chunks. The cursor records the byte offset the last parse consumed (always the end of a complete
line), a SHA-256 of every byte before it, the manifest row it was written with, and the session
context a tail can't see on its own (Codex's session id, cwd and start time, and the title).
When the prefix still matches, the text pass parses only the tail. A changed explicit
title is written onto the existing chunks. A rewrite, truncation, or invalid cursor
requires a full parse. An append based on an outdated manifest is rejected. A model
switch alone leaves the cursor and text unchanged.

**One run at a time.** An exclusive `flock` on `index.lock` next to the DB makes an
overlapping `recall index` exit 75. Ctrl-C cancels the request in flight (exit 130),
leaving committed text and embedding batches intact. The text completion checkpoint
also makes the freshness timestamp visible to searches while embedding is in progress.
Each embedding batch updates the `index_runs` checkpoint in the same transaction
as its vectors. The indexer maintains the ten slowest file entries incrementally.
After a hard kill, the next lock holder marks the checkpoint
interrupted and retains its committed counts and text completion timestamp. An
overlapping run reads pending vectors for its requested model through a read-only
connection with access to the last committed state. It attempts a nonblocking
history insert using the legacy columns when the schema is still old. A file whose text was unchanged
counts as `remodeled` as soon as an embedding batch commits. The run record prints
as JSON when stdout is redirected or `--json` is used. Progress goes to stderr.

**Model tracking and compatibility.** Semantic candidates require a non-empty vector for the query model, and model counts use the manifest's
complete-file model. A file with no chunks has no embedding work and is treated as
complete for the selected model. A one-time upgrade clears NULL and zero-length
legacy vectors and marks their files incomplete. The indexer runs the upgrade
with the exclusive lock held, after any in-flight legacy index has committed.
Until the repair commits, pending counts also include empty vectors tagged with
the selected model.
Older successful history rows use the run's end time as their text completion
timestamp.

---

## `recall <query>` — search

```
recall "QUERY" [--mode hybrid|semantic|lexical] [--source claude|codex|agy|memory]
               [--project SUBSTR] [--since YYYY-MM-DD|7d|24h] [--limit N]
               [--model NAME] [--rerank-host URL] [--rerank-model NAME]
               [--rerank-top N] [--rerank-fusion pure|rrf]
               [--include-exec] [--include-self] [--all] [--pretty]
recall memory "QUERY" [flags]                   # curated memory notes (--source memory)
recall log [--limit N] [--pretty]               # recent searches from the query log
```

```
1. Validate flags and apply SQL filters (source, escaped project LIKE,
   sessions whose last recorded event, tool calls included, is at or after since,
   files.mode <> 'exec' unless --include-exec, and the calling agent session from
   $CLAUDE_CODE_SESSION_ID, $CODEX_THREAD_ID, or $ANTIGRAVITY_CONVERSATION_ID unless
   --include-self) before scoring or limiting candidates.
2. Embed the query before opening the WAL read snapshot (10s timeout, model-aware recipe:
   qwen3 → "Instruct: …\nQuery: …", embeddinggemma → "task: search result | query: …",
   arctic-embed → "query: …", bge/nomic → "search_query: …"; optional @dim Matryoshka).
3. Inside Store.WithReadSnapshot (one consistent WAL snapshot, zero write lock):
   Semantic: stream raw float32 BLOBs via ScanEmbeddings (zero-alloc cosineBytes) over
             chunks of the same embed_model → ranked chunk list.
   Lexical:  query.go parses quoted phrases, path/code delimiters, and stopwords into
             exact / strict / relaxed tiers over multi-column Porter chunks_fts
             (bm25 weights 3.0 title, 2.0 project, 1.0 text) + cached summaries_fts.
   Hybrid:   chunk-level tiered RRF (k=60; exact=2.2, strict=1.15, relaxed=1.0,
             cross-chunk semantic boost=0.15, summary boost=0.35; negative-cosine guard)
             collapsed to one result per session via MaxP; late-hydrate winning rows via
             RowsByIDs. If query embedding fails or times out, fall back to lexical.
   --all:    intersect per-keyword session sets across chunks and cached summaries.
4. Optional cross-encoder reranking outside the SQLite snapshot (--rerank-host POST /v1/rerank,
   --rerank-top N, --rerank-fusion pure|rrf). Request failures warn and keep retrieval order.
   Generate query-centered match-dense snippets (snippet.go).
5. Log the search to the `queries` table (best-effort; never fails the search).
6. Output: compact single-line JSON by default (empty lists always serialize as []);
   --pretty → human table (datetime · source · session · project · title).
```

The default mode is **hybrid**. Explicit semantic search returns an error when query
embedding fails. All searches check the run history for the last completed text pass
and use the chunk model index to count pending vectors for the index's current model.
A text pass older than two hours and pending embeddings each get their own stderr note.

---

## Layout

```
recall-cli/
  AGENTS.md               agent orientation: package map, make check, hard invariants
  main.go                 CLI runner (`cli.run`), arg parse + dispatch, search, log
  index_cmd.go            `recall index` + `--history` orchestration and run summary
  progress.go             TTY/line progress renderer and formatting helpers
  lock_unix.go            Unix-only flock, isTerminal, termWidth (`//go:build unix`)
  sessions_cmd.go         session-manager commands: list, pin/unpin, resume
  summary_cmd.go          `recall summary` worker pool + `codex exec --ephemeral` wrapper
  json_contract_test.go   executable JSON schema, snake_case, and CLI validation checks
  scripts/release.sh      cross-compile, preflight vet/test, package, tag, and publish
  .github/workflows/      CI workflow running `make check` and `make test-race`
  internal/
    store/    SQLite store split by concern: store.go (open/meta/counts/codec),
              schema.go (DDL + migrations), chunks.go (manifest/writes/search),
              embeddings.go (pending batches + locked repair), sessions.go
              (registry/pins/summaries), runs.go (index run log), queries.go (query log)
    adapter/  Source constants, OpenSession, Discover (with scan-error tracking),
              claude.go, codex.go (plain + zstd), agy.go, info.go, mode.go, title.go
    embed/    Ollama client (batch embed + 10s-timeout query embed, model-aware conditioning)
    safehttp/ HTTP client that stays on the configured server, credential-free URLs
    index/    two-pass incremental orchestration (index.go) + sessions refresh (sessions.go)
    search/   semantic + lexical + RRF fusion, result collapsing, Reranker hook
```

---

## Session-manager commands

`list`, `pin`/`unpin`, `summary`, and `resume` exist so that a UI (the
[recall-app](https://github.com/ramsrib/recall-app) desktop client) can be a thin shell
over this binary rather than reimplementing the store. They're equally usable on their own.

The design consequence worth recording: **the `sessions` registry is separate from
`chunks`.** Listing sessions must not require a reindex — a session that was created
thirty seconds ago should appear in `recall list` immediately, and a search index is far
too expensive to keep that fresh. So `RefreshSessions` reconciles one row per session file
against disk on every `list`. When several files carry the same session ID, `list` returns only
the most recently active one. Pruning considers registry rows captured before
discovery, rechecks existence and discovery eligibility, and deletes only rows that
still match the captured stamp. Unchanged JSONL files cost a single `stat`, and
Antigravity uses its per-conversation revision and summary metadata. The metadata parser derives
a title from the first real user prompt when no title is recorded. It excludes injected
wrappers and metadata, collapses whitespace, and shortens long titles at a word boundary.
A version on registry rows triggers one refresh of older titles without re-embedding.
Summary and resume share a registry lookup that refreshes once per command on a miss.

Two other decisions in this group:

- **`summary --cached-only`** exists because a UI renders session metadata on every
  click. Generation calls `codex exec` (network, costs money), so the app must be able to
  ask "do you already have one?" without ever triggering a call. Cache validity is keyed
  on the transcript's mtime or the Antigravity revision. In `--cached-only` mode,
  a cache hit uses only the session ID, even if the registry row or transcript
  is gone. Summary accepts
  multiple IDs, generates at most four concurrently via `codex exec --ephemeral`, and
  emits one JSON line per ID in input order. `--gist` omits the full text, and errors
  are local to each ID with a nonzero exit after all output.
- **`resume` prints, never executes.** It emits the resume command as a JSON string. The
  command it emits carries `--dangerously-skip-permissions` (Claude) or
  `--dangerously-bypass-approvals-and-sandbox` (Codex) — appropriate for a deliberate
  human "put me back where I was", never for something a tool runs on your behalf. The
  decision to run it stays with the caller. For Antigravity it prints
  `cd <workspace> && agy --conversation <id>` with shell-quoted arguments as needed.
  For an archived Codex session it puts `codex unarchive <id> &&` in front.

---

## Open / future work

- **Click-through / open logging for self-labeling evals:** record which session is resumed or opened after a search (in `recall resume` / `recall-app`) so `queries` becomes an implicit relevance dataset without manual judging.
- **Memory vs. session ranking calibration:** evaluate default `hybrid` search on a memory-aware fixture (grading both sessions and curated `memory` notes) to verify whether memory notes rank at the right balance relative to session transcripts.
- **Optional `--full` span view:** print surrounding turns around the matching chunk instead of only the 220-rune snippet.
- **Optional cross-encoder reranker deployment:** `recall` already supports `--rerank-host` + `--rerank-fusion pure|rrf` (benchmarked in [`docs/embedding-models.md`](./docs/embedding-models.md)); in `hybrid` mode `embeddinggemma` alone already reaches 100% Recall@5, so running a persistent `/v1/rerank` daemon is only worth it for heavy semantic-only workflows.
- **Scale ceiling (`sqlite-vec` / ANN):** streaming brute-force cosine (`ScanEmbeddings`) over ~70k interactive 768d vectors runs in ~1s; only revisit ANN if interactive corpora grow far past 100k–200k chunks.
- **Non-local / cloud history** (claude.ai web chats, cloud memory): not on disk, would require an export/API path; out of scope unless a local export exists.
