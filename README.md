# recall

You solved this before. Six weeks ago, in a session you can't find.

Claude Code, Codex, and Google Antigravity keep session history on disk.
`recall` indexes it into one local SQLite store and answers
natural-language or keyword queries from the terminal — hybrid **semantic + full-text**
ranking, single Go binary, no cloud service in the retrieval path.

```sh
$ recall "how did I fix the pyexpat linking" --pretty
DATETIME          SOURCE  SESSION   PROJECT     TITLE
2026-04-17 22:31  claude  4a4b4bfe  build-tools  Static-linking pyexpat into the wheel
```

It also doubles as a session manager: list, pin, summarize, and resume past sessions
(see [Command reference](#command-reference)).

> **Privacy, stated precisely:** indexing and search are local — but `recall summary`
> sends transcript text to the `codex` CLI, and a remote `OLLAMA_HOST` sends text
> off-box. Read [Privacy & network behavior](#privacy--network-behavior) before you
> point this at sensitive transcripts.

## Documentation map

| Doc | What it covers |
|---|---|
| [`AGENTS.md`](./AGENTS.md) | Concise orientation for coding agents: repo map, `make check`, and hard invariants. |
| [`DESIGN.md`](./DESIGN.md) | Architecture, schema, every design decision + the alternatives rejected (why SQLite over LanceDB/DuckDB/turbopuffer, why Go, why brute-force vectors). |
| [`docs/embedding-models.md`](./docs/embedding-models.md) | Which embedding model recall uses and **why** — the bge-m3 vs qwen3 comparison, results, and the decision. |
| [`docs/evaluating-embeddings-101.md`](./docs/evaluating-embeddings-101.md) | **Beginner's guide** — what embeddings are, how search is benchmarked, what Recall@k / MRR mean. Read this if the comparison doc feels jargon-heavy. |
| [`eval/`](./eval/) | The benchmark that picked the default model: query set (`fixture.json`), harness (`run.py`), results (`results.json`). **Not reproducible by outsiders** — see [Evaluation](#evaluation-and-why-you-cant-reproduce-it). |

## Prerequisites

- **Go** — only if you build from source. `go.mod` declares **1.26.3**, so that's the
  minimum the toolchain will accept. The result is a single binary (no cgo). Not needed
  if you install with Homebrew.
- **[Ollama](https://ollama.com)**, running, with an embedding model pulled:
  ```sh
  ollama pull qwen3-embedding:0.6b   # 639 MB
  ```
  Required for generating embeddings and semantic search. Text indexing, lexical
  search, and `--all` work without it. Hybrid search falls back to lexical when it
  can't embed the query.
- **[`codex`](https://github.com/openai/codex) CLI** — *only* for `recall summary`, which
  shells out to it. Must be installed **and authenticated**. Every other command works
  without it.

Developed and used on macOS (arm64) and cross-compiled for macOS and Linux
(`darwin`/`linux`, `arm64`/`amd64`). Unix-only (`flock` and `ioctl` for single-instance
locking and terminal width); Windows is not supported.

## Install

**Homebrew** (easiest — prebuilt binary, no Go toolchain needed):

```sh
brew install ramsrib/tap/recall
```

**`go install`** (installs the binary as `recall-cli`; rename or alias it to `recall`):

```sh
go install github.com/ramsrib/recall-cli@latest
```

**From source:**

```sh
git clone https://github.com/ramsrib/recall-cli
cd recall-cli
make install        # builds and installs recall → ~/.local/bin
```

`make install` warns if `~/.local/bin` isn't on your `PATH` and prints how to add it.
Install elsewhere with `make install BINDIR=/usr/local/bin`.

```sh
make            # list all targets
make build      # build ./recall in the repo dir only
make check      # gofmt check, go vet, go test, and cross-compile checks
make test       # run unit and CLI tests
make uninstall  # remove the installed binary
make clean      # remove the local build artifact
```

Or plain Go: `go build -o recall .`

## Quickstart

```sh
ollama serve &                 # if it isn't already running
ollama pull qwen3-embedding:0.6b

recall index                   # first run embeds everything — minutes, not seconds
recall "that vector db tradeoff discussion" --pretty
```

`recall index` first makes new and changed sessions searchable by keyword, then catches
up on embeddings. The first embedding pass can take minutes. When a Claude Code or
Codex transcript grows, recall only reads the new tail and reuses same-model vectors
for text already present in that file. Only one `recall index` runs at a time.

## Command reference

Commands default to **compact JSON on stdout**. `--pretty` displays human-readable
output. Progress, warnings, and notes go to **stderr**, so stdout stays clean JSON.

### `recall index [--model NAME]`

Reconciles the index with disk in two passes. The first pass parses new and changed
sessions, writes searchable text (splitting long messages at 2,000-rune windows), and
removes deleted sessions (skipping deletions for any source whose directory scan hit a
permission or I/O error). The second pass embeds pending chunks via Ollama and updates
their vectors in place. Both passes use `~/.config/recall/index.db`.

- `--model NAME` embeds chunks that lack a vector for that model. Default precedence is
  `--model` → `$RECALL_EMBED_MODEL` → the index's recorded model → `qwen3-embedding:0.6b`,
  so a plain scheduled `recall index` does not silently undo a manual model switch.
- If Ollama is unreachable, recall exits 0 after indexing text and reports the remaining
  chunks and the connection error on stderr. The next run resumes embedding. Invalid
  `OLLAMA_HOST` values and server embedding errors also leave the text searchable and
  make recall exit nonzero.
- The index also refreshes the sessions registry that `recall list` reads.
- Stderr shows text and embedding progress. A terminal shows the current file on a live
  line. Other clients get plain lines plus a heartbeat every 15 seconds during long requests.
- The run record includes status, timing, file counts, committed embeddings,
  `pending_chunks`, and `embed_error`. It goes to stdout when redirected or when
  `--json` is set.
- Ctrl-C cancels the current request and keeps committed text and embedding batches
  (exit 130). An overlapping run exits 75 and reads the last committed pending count
  for its requested model through a read-only connection.

### `recall index --history [--limit N] [--pretty]`

Every `recall index` is logged to an `index_runs` table, whoever started it: you, a
scheduled job, an agent, or a GUI client. `--history` lists the most recent runs as JSON
(`--pretty` for a table). Each record includes the status (`running` after the text pass,
then `ok`, `error`, or `interrupted`, or `locked` for a refused run), duration, time spent
embedding, embedding host, pending chunk count and embedding error, and slowest files.
`remodeled` counts files with unchanged text for which at least one embedding batch
committed in the run. Each embedding batch saves its progress with its vectors.
After a hard kill, the next index run marks the abandoned checkpoint interrupted and
reports the committed progress.

### `recall "QUERY" [flags]`

The default command — anything that isn't a known subcommand is treated as a query.
Results are collapsed to **one row per session** (best-scoring chunk wins). Missing
transcripts are filtered before the result limit. For Antigravity, recall checks
conversation IDs in a snapshot of the backing database. Search reports on stderr when the last completed text pass is more
than two hours old or chunks are waiting for embeddings. An untitled session uses its
first real user prompt as its title.

| Flag | Default | Meaning |
|---|---|---|
| `--mode hybrid\|semantic\|lexical` | `hybrid` | `semantic` = embeddings only; `lexical` = FTS5/BM25 keywords only; `hybrid` = both, merged with Reciprocal Rank Fusion, with a lexical fallback if query embedding fails or times out (10s). Unknown values exit 2. |
| `--all` | off | Session-level AND: which session mentions *every* one of these words *somewhere* (even in different messages)? Pure lexical, no embeddings. |
| `--source claude\|codex\|agy` | all | Restrict to one tool. Unknown values exit 2. |
| `--project SUBSTR` | — | Literal substring match on the session's working directory (`%` and `_` are escaped). |
| `--since DATE\|DUR` | — | Only sessions on/after this time: `YYYY-MM-DD` (local midnight), RFC3339, or relative (`7d`, `2w`, `24h`). |
| `--limit N` | `20` | Max results. |
| `--model NAME` | the index's current model | Rank against another model's vectors (they must already be indexed under it). |
| `--include-exec` | off | Include non-interactive runs (`codex exec`, headless `claude -p`) and Codex/Antigravity subagents, which are hidden by default. |
| `--include-self` | off | Include the calling agent session (`$CLAUDE_CODE_SESSION_ID`, `$CODEX_THREAD_ID`, or `$ANTIGRAVITY_CONVERSATION_ID`). By default all search modes exclude it before ranking. |
| `--pretty` | off | Human table (`DATETIME · SOURCE · SESSION · PROJECT · TITLE`) instead of JSON. |

Flags may appear **before or after** the query; pass `--` to search for tokens starting
with `-`. JSON fields: `source, session_id, project, title, role, ts, path, score,
snippet`. For Antigravity, `path` is a `conversation_summaries.db#<conversation-id>`
locator. Claude Code and Codex report the transcript file path.

```sh
recall "how did I fix the pyexpat linking"
recall --mode semantic "that vector db tradeoff discussion"
recall --mode lexical  "pyexpat"
recall "webhook retry backoff timeout" --all
recall "deploy script" --project backend --since 2026-05-01 --limit 10 --pretty
```

**`--all` vs the modes.** The modes match *within a single chunk* (one message span) and
rank by relevance. `--all` intersects per-keyword *session* sets — use it to pin down one
specific conversation from a handful of distinctive words that were never in the same
sentence.

### `recall list [flags]`

One row per session, newest activity first, with pin/summary state. Reads the sessions
registry (not the chunk index) and refreshes it from disk first, so **new sessions appear
without a reindex**. For untitled sessions, the registry derives a title of up to 80
characters from the first user prompt, skipping injected text such as command wrappers,
system reminders, tool results, hook output, and pasted content.

| Flag | Default | Meaning |
|---|---|---|
| `--mode interactive\|exec\|all` | `interactive` | Which session kinds to include. Default hides non-interactive `codex exec`/headless runs. |
| `--source`, `--project`, `--since` | — | Same as search. |
| `--limit N` | `0` (all) | Max sessions. |
| `--pretty` | off | Table: `DATETIME · SOURCE · SESSION · PROJECT · TITLE · FLAGS`. Flags are 📌 pinned, ✶ has summary, ⚙ exec. |

### `recall pin <session-id>` / `recall unpin <session-id>`

Mark a session as pinned (surfaced first in the pinned group of a manager UI). `--source
claude|codex|agy` is auto-detected if omitted (`pin` refreshes the sessions registry on a
miss; `unpin` checks the `pins` table directly so deleted/pruned sessions can still be
unpinned). Purely local bookkeeping in the `pins` table.

### `recall summary ID [ID...] [flags]`

Generates and caches an overview for each session with a gist, key points, outcome, and
next steps. Up to four generations run concurrently. Output is one compact JSON object
per ID in argument order. Every successful object includes `gist`, which is empty if
the summary has no `Gist:` line. A failed ID emits `{"session_id":"…","error":"…"}`, and
the command exits nonzero after printing every result.

Summary and resume look up IDs in the sessions registry and refresh it from disk on a
miss, so they can open sessions before indexing.

> ⚠️ **This command sends transcript content off your machine.** It renders the session
> to plain text, caps it at **48,000 runes** (head + tail, middle elided), and pipes it
> into `codex exec --ephemeral` on stdin. Ephemeral execution avoids writing summary
> session rollouts. Codex is normally network-backed by OpenAI, so the
> transcript goes wherever your Codex configuration sends it, and it costs whatever your
> Codex usage costs. This is the **only** command that does this.

| Flag | Meaning |
|---|---|
| `--refresh` | Ignore the cache and regenerate. |
| `--cached-only` | Return a saved summary even if the transcript is gone. Return an empty summary for a known session with no cached summary. Generation is disabled. |
| `--model NAME` | Codex model to use (also checked against cached summaries). Default: whatever codex is configured with. |
| `--gist` | Omit the full `summary` field from JSON. |
| `--pretty` | Print each gist as plain text. With several IDs, prefix each line with its ID. |

Each `codex exec` call times out after 3 minutes by default (`RECALL_SUMMARY_TIMEOUT`),
and Ctrl-C cancels in-flight summaries (exit 130). Requires an installed and authenticated
`codex` CLI. Looked up on `PATH` and at `/opt/homebrew/bin/codex`, `~/.local/bin/codex`,
`/usr/local/bin/codex`.

### `recall resume <session-id>`

Prints the command that would resume a session, plus its working directory, as JSON:
`{source, session_id, cwd, command, path}`.

> ⚠️ **The Claude Code and Codex commands disable permission prompts.** They are
> `claude --dangerously-skip-permissions --resume <id>` for Claude sessions and
> `codex --dangerously-bypass-approvals-and-sandbox resume <id>` for Codex sessions —
> flags that let the resumed agent read, write, and execute without prompting you.
>
> `recall resume` **only prints this string. It never executes it.** Nothing runs unless
> you copy the command and run it yourself. If you'd rather resume with approvals intact,
> drop the dangerous flag and run `claude --resume <id>` / `codex resume <id>` by hand.
> If you pipe `recall resume` into a shell, you own that decision.

Antigravity sessions print `cd <workspace> && agy --conversation <id>`, using
your home directory when no workspace is recorded.

### `recall log [--limit N] [--pretty]`

Recent searches, newest first. **Every search is logged**, non-optionally, to the
`queries` table in the local DB: timestamp, query text, mode, filters, model, result
count, top sessions returned, latency. Written best-effort — a logging hiccup warns on
stderr but never fails your search.

It exists to power real-usage eval sets (vs. synthetic queries), query analytics, and
search history. Clear it with:

```sh
sqlite3 ~/.config/recall/index.db 'DELETE FROM queries'
```

## Privacy & network behavior

recall is **local-first, not local-only.** Precisely:

**Stays on your machine (with a default, local Ollama):**
- Reading and parsing transcripts.
- Chunking, embedding (Ollama at `http://localhost:11434`), and storing vectors.
- All search — semantic, lexical, hybrid, `--all`.
- The query log, pins, and the sessions registry.

**Leaves your machine:**
- **`recall summary`** pipes up to 48,000 runes of transcript into `codex exec --ephemeral`
  ([`summary_cmd.go`](./summary_cmd.go)). Codex is network-backed by OpenAI in normal
  use. If a session's content shouldn't reach a third-party API, don't summarize it.
  No other command calls out to anything.
- **A non-local `OLLAMA_HOST`.** It defaults to `http://localhost:11434`, but it's a plain
  env var — point it at a remote Ollama and every chunk you index and every query you
  type is sent to that server ([`internal/embed/ollama.go`](./internal/embed/ollama.go)).

**What the database actually holds.** `~/.config/recall/index.db` is not an opaque vector
blob. It stores **verbatim copies of your transcript text** (the `chunks` table, mirrored
into an FTS5 index), file paths, your full query history, pins, and generated summaries.
Treat it as being as sensitive as the transcripts themselves. New directories are created
`0700` and new DB/lock files `0600`.

**To delete everything recall created:**

```sh
rm -rf ~/.config/recall     # index, query log, pins, summaries — all of it
```

Deleting the index preserves the original sessions in `~/.claude`, `~/.codex`, and
`~/.gemini`.

## What is and isn't indexed

**Sources.** Fixed, built-in locations only — there is no config for custom transcript
roots, and `XDG_CONFIG_HOME` is not honored:
- `~/.claude/projects/<encoded-cwd>/<session-uuid>.jsonl`
- `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl` and `~/.codex/archived_sessions/rollout-*.jsonl`
  plus their zstd-compressed `.jsonl.zst` variants. Recall indexes the plain file when both
  versions exist side by side.
- `~/.gemini/antigravity-cli/conversation_summaries.db` and
  `~/.gemini/antigravity/conversation_summaries.db` for the CLI and desktop app,
  respectively, with `history.jsonl` in each directory when available. Both use
  `--source agy`.

**Indexed:**
- Claude: `user` and `assistant` messages — `text` blocks **and `thinking` blocks**;
  titles from `custom-title` (`/rename`), `ai-title`, `agent-name`, or first real prompt.
- Codex: `user` and `assistant` messages (with per-line timestamps; forked rollouts keep
  their own first `session_meta` ID rather than the parent's).
- Antigravity: title, workspace, activity time, and user and agent text from
  the summaries database and its FTS table. If a conversation has no FTS user
  text, recall uses prompts linked by conversation ID in `history.jsonl`.
  Sessions with only metadata still appear in `recall list`.

**Not indexed:**
- **Tool calls and tool results.** `tool_use` / `tool_result` blocks are explicitly
  skipped. Search finds the *conversation*, not the command output. (This is why a query
  for a filename you only ever saw in a tool result may come up empty.)
- Codex `developer` / `system` records.
- Claude sub-agent transcripts (`<session-id>/subagents/agent-*.jsonl`) — they carry the
  parent's session id and would create duplicate rows.
- `*.mentes.jsonl` session-link sidecar files.
- Codex `logs_2.sqlite` (TRACE diagnostics) and legacy pre-2025 `.json` sessions.
- Antigravity's per-conversation protobuf step payloads.

**Indexed but hidden by default:** non-interactive runs (`codex exec`, `claude -p`/SDK)
and Codex/Antigravity subagent threads. Pass `--include-exec` to search them or
`--mode exec|all` to list them.

## Config

| Env | Default | Purpose |
|---|---|---|
| `RECALL_EMBED_MODEL` | index's recorded model, else `qwen3-embedding:0.6b` | Embedding model **at index time**. See the caveat below. |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama HTTP or HTTPS server. A bare host uses HTTP on port 11434 unless a port is supplied. Non-local values send your content off-box. |
| `RECALL_SUMMARY_TIMEOUT` | `3m` | Per-session timeout for `codex exec` during `recall summary` (Go duration, e.g. `90s`, `5m`). |

⚠️ **`RECALL_EMBED_MODEL` does not control search.** At search time (without an explicit
`--model`), recall reads the model from the DB's own metadata — the model the index was
last built with — and ignores the env var. This is deliberate: a query must be embedded
with the same model as the vectors it's compared against, or cosine similarity is
meaningless. Precedence for search is `--model` → the index's recorded model. Precedence
for indexing is `--model` → `$RECALL_EMBED_MODEL` → the index's recorded model →
`qwen3-embedding:0.6b`.

Index lives at `~/.config/recall/index.db`.

## Switching embedding models

Each chunk records its embedding model. A file is marked complete for a model once all
of its chunks have vectors for that model. Switching models with `recall index --model NAME`
leaves unchanged text in place and updates pending vectors in batches. The next run
resumes an interrupted switch.

Semantic search ranks chunks embedded with the query model. Lexical search and `--all`
can find all indexed text, including chunks waiting for vectors.

The default is `qwen3-embedding:0.6b`, chosen by a head-to-head eval against `bge-m3`
(both 1024-dim, so switching is drop-in) — see
[`docs/embedding-models.md`](./docs/embedding-models.md).

## Evaluation (and why you can't reproduce it)

[`eval/`](./eval/) holds the labeled benchmark that picked the default model: 22
natural-language queries, a harness that drives the real `recall` binary, and the
resulting Recall@k / MRR scores.

**It is not reproducible by anyone but the original author, by construction.** The gold
answers in `eval/fixture.json` are session-id prefixes from a *private local transcript
corpus*. You do not have those sessions, so on your machine every query scores zero. The
harness and the methodology are the reusable parts — the numbers are not independently
verifiable, and you should read them as a documented decision rather than a public
benchmark. To evaluate on your own corpus, replace `fixture.json` with queries and gold
session ids drawn from *your* index.

## Troubleshooting

**`ollama unreachable at http://localhost:11434 (is it running?)`**
Start it: `ollama serve`. If Ollama lives elsewhere, set `OLLAMA_HOST` — and note that a
remote host means your content leaves the machine.

**`ollama /api/embed 404: model "qwen3-embedding:0.6b" not found`**
`ollama pull qwen3-embedding:0.6b`. Confirm with `ollama list`.

**`index is empty — run 'recall index' first`**
Semantic/hybrid search needs a model recorded in the DB, which only `recall index`
writes. If `recall index` reported `0 sessions/files`, nothing was discovered — check that
the source paths above exist and contain sessions.

**Search returns nothing, but you know the session exists.**
In order of likelihood: (1) it's a `codex exec`/headless run — add `--include-exec`
(or it's the Claude Code session you're searching from — add `--include-self`);
(2) the text you're searching for only ever appeared in a *tool result*, which isn't
indexed; (3) the session was indexed under a different embedding model — check for the
stderr note and re-run `recall index`; (4) `--project` / `--since` filtered it out.

**`recall: N chunks not yet embedded; newest sessions match by keyword only`**
Run `recall index` with Ollama reachable to fill in vectors for the current model.

**First index is very slow.** Expected — it embeds your entire history (roughly 5 chunks/s
for qwen3 on an M-series Mac). Keyword search is available as soon as the text is written.

**`codex CLI not found (needed for summaries)`**
Only `recall summary` needs it. Install and authenticate the `codex` CLI, or don't use
that command.

**Corrupt or incompatible index.** There's no repair path and no version negotiation — the
index is a derived artifact. Delete it and rebuild: `rm -rf ~/.config/recall && recall
index`. Schema upgrades that *can* be done in place (adding the per-file model columns)
happen automatically on open.

## Roadmap

- Reranker stage (`bge-reranker-v2-m3`) — the `Reranker` extension point is already wired
  in `internal/search`.
- `--full` to print the matching transcript span.

## Related

- [recall-app](https://github.com/ramsrib/recall-app) — desktop session manager built on
  this CLI. `list`, `pin`, `summary --cached-only`, and `resume` exist to serve it, and
  are equally usable on their own.

## License

MIT — see [`LICENSE`](./LICENSE).
