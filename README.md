# recall

**Local-first semantic + full-text search and session manager for Claude Code, Codex CLI, and Google Antigravity (`agy`) session history.**

[![CI](https://github.com/ramsrib/recall-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/ramsrib/recall-cli/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ramsrib/recall-cli)](https://github.com/ramsrib/recall-cli/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
[![Platform: macOS | Linux](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey.svg)](#install)

You solved this before. Six weeks ago, in a session you can't find.

Claude Code, OpenAI Codex CLI, and Google Antigravity keep your coding session history on disk. `recall` indexes all three into one local SQLite database and answers natural-language or keyword queries from the terminal: hybrid **semantic + full-text (BM25)** search, single static Go binary, no cloud service in the retrieval path.

```sh
$ recall "how did I fix the pyexpat linking" --pretty
DATETIME          SOURCE  SESSION   PROJECT      TITLE
2026-04-17 22:31  claude  4a4b4bfe  build-tools  Static-linking pyexpat into the wheel
```

It also doubles as a cross-tool session manager: **list, pin, summarize, and resume** past sessions from one CLI.

> **Privacy, stated precisely:** indexing and search stay on your machine (with default local Ollama and reranking disabled). Content leaves your machine only when you run `recall summary` (pipes transcript text to `codex exec --ephemeral`), set a remote `OLLAMA_HOST`, or configure a remote `--rerank-host` / `RECALL_RERANK_HOST`. Read [Privacy and network behavior](#privacy-and-network-behavior) before pointing `recall` at sensitive transcripts.

**Contents:** [Highlights](#highlights) · [Install](#install) · [Quickstart](#quickstart) · [Using with AI agents](#using-with-ai-agents) · [Command reference](#command-reference) · [Privacy](#privacy-and-network-behavior) · [What is indexed](#what-is-and-isnt-indexed) · [Config](#config) · [Troubleshooting](#troubleshooting) · [Docs](#documentation)

---

## Highlights

- **Hybrid search across 3 coding agents + curated memory:** Combines Ollama vector embeddings (`embeddinggemma`, `qwen3-embedding:0.6b`, Matryoshka `model@dim`) with multi-column Porter SQLite FTS5/BM25 (`title`, `project`, `text` + cached `summaries_fts`) via chunk-level tiered Reciprocal Rank Fusion (RRF), optional HTTP cross-encoder reranking (`--rerank-host`, `--rerank-fusion rrf`), and automatic lexical fallback if Ollama is offline or times out.
- **Native support for modern formats:** Reads Claude Code JSONL transcripts, Codex CLI plain and zstd-compressed (`.jsonl.zst`) rollouts, Antigravity (`agy`) CLI + desktop SQLite stores, and curated Claude/Codex memory files (`recall memory`).
- **Fast incremental indexing & index hygiene:** Strips injected harness boilerplate, embeds interactive sessions by default (`--embed-exec` opt-in), uses boundary-aware 1,600-rune chunking with short-turn pairing, tail-only append cursors, vector reuse across edits and `.jsonl` to `.jsonl.zst` compression, resumable 64-chunk embedding batches, and single-instance file locking (`flock`).
- **Agent-first CLI design:** Compact single-line JSON on stdout by default (`--pretty` for human tables), clean stderr diagnostics, automatic caller-session exclusion (`--include-self`), and default hiding of non-interactive/subagent runs (`--include-exec`).
- **Session management built in:** `recall list`, `pin`/`unpin`, parallel cached `summary`, and `resume` work even for brand-new sessions before indexing.
- **Zero-dependency runtime:** Single pure-Go binary (`CGO_ENABLED=0`), embedded pure-Go SQLite (`modernc.org/sqlite`), private `0700`/`0600` local storage.

---

## Install

### Homebrew (macOS & Linux, recommended)

Prebuilt binary, no Go toolchain required:

```sh
brew install ramsrib/tap/recall
```

### `go install`

Requires Go 1.26.3+ (installs as `recall-cli`; alias or rename to `recall`):

```sh
go install github.com/ramsrib/recall-cli@latest
```

### From source

```sh
git clone https://github.com/ramsrib/recall-cli
cd recall-cli
make install        # builds and installs recall -> ~/.local/bin (override with BINDIR=...)
```

Common Make targets:

```sh
make            # list all targets
make build      # build ./recall in the repo directory
make check      # gofmt check, go vet, go test, and darwin/linux cross-compile checks
make test       # run unit and CLI tests
make test-race  # run tests with Go's race detector
make uninstall  # remove the installed binary
make clean      # remove local build artifacts
```

**Platform support:** macOS and Linux (`arm64` and `amd64`). Unix-only (`flock` and `ioctl` for single-instance locking and terminal width); Windows is not supported.

---

## Quickstart

For semantic and hybrid search, install [Ollama](https://ollama.com) and pull the default embedding model (621 MB):

```sh
ollama serve &                        # if not already running
ollama pull embeddinggemma
```

*(Ollama is optional for keyword search: text indexing, `--mode lexical`, `--all`, and `recall list` all work without it, and hybrid search falls back to lexical automatically.)*

Then index your sessions and search:

```sh
recall index                          # pass 1 indexes text in seconds; pass 2 embeds chunks
recall "that vector db tradeoff discussion" --pretty
recall "pyexpat" --project build-tools --since 7d --pretty
```

`recall index` updates searchable text first so keyword search is ready immediately, then catches up on embeddings in resumable batches. When a live transcript grows, `recall` reads only the appended tail and keeps the vectors it already has.

---

## Using with AI agents

`recall` is built to be invoked directly by Claude Code, Codex CLI, and Antigravity agents instead of grepping gigabytes of raw JSONL:

```sh
recall "how did we configure nginx retries"                  # compact JSON on stdout
recall "webhook backoff retry" --all --since 14d --limit 5   # session-level keyword AND
recall summary <id1> <id2> --gist                            # parallel 1-line gists for picking a thread
recall resume <id>                                           # prints cwd + resume command as JSON
```

- **Stdout is always clean JSON** (empty lists are `[]`, never `null`). Progress and staleness notes go to stderr.
- **Self-exclusion by default:** When an agent calls `recall` from inside a session, `recall` automatically hides that session (`$CLAUDE_CODE_SESSION_ID`, `$CODEX_THREAD_ID`, or `$ANTIGRAVITY_CONVERSATION_ID`) so the agent doesn't retrieve its own current prompt. Pass `--include-self` to override.
- **Noise filtered out:** Non-interactive runs (`codex exec`, headless `claude -p`) and Codex/Antigravity subagent threads are hidden by default. Pass `--include-exec` (or `list --mode all`) to include them.

---

## Command reference

All commands emit **compact JSON on stdout** by default (`--pretty` for human tables). Progress, warnings, and errors go to **stderr**.

### `recall "QUERY" [flags]`

The default command: anything that isn't a known subcommand is treated as a search query. Results collapse to **one row per session** (highest-scoring chunk wins), filtering deleted transcripts and excluded `exec`/subagent sessions before applying `--limit`.

| Flag | Default | Meaning |
|---|---|---|
| `--mode hybrid\|semantic\|lexical` | `hybrid` | `semantic` = embeddings only; `lexical` = multi-column Porter FTS5/BM25 + cached summaries; `hybrid` = chunk-level tiered RRF merge of both, with lexical fallback if query embedding fails or times out (10s). Invalid values exit `2`. |
| `--all` | off | Session-level AND: matches sessions containing *every* keyword somewhere across messages or cached summaries (pure lexical, no Ollama needed). |
| `--source claude\|codex\|agy\|memory` | all | Restrict results to one tool or curated memory files (`recall memory "QUERY"` is shorthand for `--source memory`). Invalid values exit `2`. |
| `--project SUBSTR` | none | Literal substring match on the session working directory (`%` and `_` are escaped). |
| `--since DATE\|DUR` | none | Sessions active on/after this time, by the last event in the transcript, tool calls included (the matching message itself can be older): `YYYY-MM-DD` (local midnight), RFC3339, or relative offset (`7d`, `2w`, `24h`). |
| `--limit N` | `20` | Max session results. |
| `--model NAME` | index's current model | Query vectors stored under a specific embedding model (supports `NAME@DIM` Matryoshka specs). |
| `--rerank-host URL` | `$RECALL_RERANK_HOST` | Optional HTTP cross-encoder reranker (`POST /v1/rerank`); empty disables reranking. Failures fall back to retrieval order. |
| `--rerank-model NAME` | `$RECALL_RERANK_MODEL` | Optional reranker model name sent in `/v1/rerank`. |
| `--rerank-top N` | `25` | Maximum session candidates sent to the reranker (at least `1`). |
| `--rerank-fusion pure\|rrf` | `pure` | `pure` uses the reranker's order; `rrf` blends it equally with retrieval order (retrieval wins ties). |
| `--include-exec` | off | Include non-interactive runs (`codex exec`, `claude -p`/SDK) and Codex/Antigravity subagents. |
| `--include-self` | off | Include the calling agent session (`$CLAUDE_CODE_SESSION_ID`, `$CODEX_THREAD_ID`, `$ANTIGRAVITY_CONVERSATION_ID`). |
| `--pretty` | off | Human-readable table (`DATETIME · SOURCE · SESSION · PROJECT · TITLE`). |

Flags may appear **before or after** the query; use `--` to search for terms starting with `-`.

JSON fields: `source`, `session_id`, `project`, `title`, `role`, `ts`, `path`, `score`, `snippet`. (For Antigravity, `path` is a `conversation_summaries.db#<conversation-id>` locator.)

```sh
recall "how did I fix the pyexpat linking"
recall --mode semantic "that vector db tradeoff discussion"
recall --mode lexical "pyexpat"
recall "webhook retry backoff timeout" --all
recall "deploy script" --project backend --since 7d --limit 10 --pretty
recall --mode lexical -- --dangerously-skip-permissions
```

**`--all` vs. search modes:** `hybrid`/`semantic`/`lexical` rank individual message chunks. `--all` intersects per-keyword *session* sets, which is ideal for pinning down one conversation from distinctive words that appeared in different turns.

### `recall memory "QUERY" [flags]`

Shorthand for searching curated Claude Code (`~/.claude/projects/*/memory/**/*.md`) and Codex (`~/.codex/memories/**/*.md`) memory notes (locks `--source memory`; accepts all other search flags).

### `recall index [--model NAME] [--embed-exec] [--json]`

Reconciles `~/.config/recall/index.db` with disk in two passes:

1. **Text pass:** Discovers new and changed transcripts and curated memory notes, strips injected boilerplate, splits long messages into boundary-aware 1,600-rune chunks (pairing short adjacent user turns with replies), updates SQLite + multi-column Porter FTS5, refreshes the sessions registry, and prunes deleted files (skipping deletions for any source whose directory scan hit a permission or I/O error, which also makes the run exit `1` once the other sources are updated, as does a transcript that can't be read, and preserving old rows if a `.jsonl` to `.jsonl.zst` replacement fails to parse).
2. **Embedding pass:** Embeds pending interactive chunks via Ollama in resumable 64-chunk batches and updates vectors in place. Pass `--embed-exec` to also embed non-interactive `exec`/subagent sessions (by default they are text-indexed only). Later runs with that model continue until all of them are embedded, unless you pass `--embed-exec=false`.

- **Model precedence:** `--model` → `$RECALL_EMBED_MODEL` → an unfinished model switch → the index's current model → `embeddinggemma` (so a scheduled `recall index` finishes a manual model switch and never silently undoes it).
- **Offline resilience:** If Ollama is unreachable, `recall index` finishes text indexing, records `pending_chunks` and `embed_error`, and exits `0`. The next run resumes embedding. Invalid `OLLAMA_HOST` or server errors exit `1` while keeping searchable text intact.
- **Safe concurrency & interrupts:** Exclusive `flock` prevents overlapping runs (exit `75`, `EX_TEMPFAIL`). Ctrl-C cancels cleanly and keeps all committed text and embedding batches (exit `130`).
- **Machine output:** Prints the JSON run record to stdout when stdout is redirected or `--json` is passed.

### `recall index --history [--limit N] [--pretty]`

Lists recent `recall index` runs (status: `running`, `ok`, `error`, `interrupted`, or `locked`), duration, embedding time, host, file counts, pending chunks, errors, and the 10 slowest files.

### `recall list [flags]`

Lists one row per session (newest activity first) with pin and summary state. Refreshes the sessions registry directly from disk, so **brand-new sessions appear immediately without a reindex**. Untitled sessions derive a title (up to 80 characters) from their first real user prompt, stripping injected wrappers and hook noise.

| Flag | Default | Meaning |
|---|---|---|
| `--mode interactive\|exec\|all` | `interactive` | Filter by session kind (hides non-interactive runs and subagents by default). |
| `--source`, `--project`, `--since` | none | Same filters as search. |
| `--limit N` | `0` (all) | Max sessions to return. |
| `--pretty` | off | Table with flags: 📌 pinned, ✶ has summary, ⚙ exec/subagent. |

### `recall pin <session-id>` / `recall unpin <session-id>`

Manages local session pins, one ID per call (`--source claude|codex|agy` auto-detected if omitted). `pin` refreshes the registry on a miss and fails if the session does not exist in that source; `unpin` checks the `pins` table directly so deleted/pruned sessions can still be unpinned.

### `recall summary ID [ID...] [flags]`

Generates and caches structured session overviews (`Gist`, `Key points`, `Outcome`, `Next`). Runs up to 4 generations concurrently and emits one JSON object per ID in argument order (errors emit `{"session_id":"...","error":"..."}` and exit `1` after printing all results). Works on newly started sessions before indexing.

> **Network notice:** `recall summary` renders the transcript to plain text, caps it at **48,000 runes** (head + tail, middle elided), and pipes it into `codex exec --ephemeral`. Requires an installed and authenticated [`codex`](https://github.com/openai/codex) CLI. This is the **only** command that sends transcripts to a third-party model API.

| Flag | Meaning |
|---|---|
| `--refresh` | Ignore the cache and regenerate. |
| `--cached-only` | Return a cached summary without calling `codex` (works even if the transcript was deleted; returns empty summary on a miss for a known session). |
| `--model NAME` | Codex model to use (also matched against cached summaries when set). |
| `--gist` | Omit the full `summary` field from JSON output. |
| `--pretty` | Print each gist as plain text (prefixed with ID when multiple IDs are given). |

Each `codex exec` call times out after 3 minutes by default (`RECALL_SUMMARY_TIMEOUT`), and Ctrl-C cancels in-flight summaries (exit `130`).

### `recall resume <session-id>`

Prints the working directory and resume command as JSON: `{"command", "cwd", "path", "session_id", "source"}`. Finds unindexed sessions on disk.

> **Safety notice:** `recall resume` **only prints the command; it never executes it.** For Claude Code and Codex, the printed command includes `--dangerously-skip-permissions` / `--dangerously-bypass-approvals-and-sandbox`. Drop those flags if you want interactive approval prompts. For Antigravity, it prints `cd <workspace> && agy --conversation <id>`. For an archived Codex session, the command starts with `codex unarchive <id>`, because Codex cannot resume it before that.

### `recall log [--limit N] [--pretty]`

Shows recent searches (newest first) from the local `queries` table. Every search is logged best-effort for query history and real-usage eval sets. Clear with:

```sh
sqlite3 ~/.config/recall/index.db 'DELETE FROM queries'
```

---

## Privacy and network behavior

`recall` is **local-first, not local-only**:

**Stays on your machine (default local Ollama):**
- Transcript discovery and parsing.
- Chunking, embedding via `http://localhost:11434`, and vector storage.
- All search modes (`hybrid`, `semantic`, `lexical`, `--all`), `list`, `pin`, `resume`, and `log`.

**Leaves your machine:**
- **`recall summary`** pipes up to 48,000 runes of transcript text into `codex exec --ephemeral` ([`summary_cmd.go`](./summary_cmd.go)). Don't run `summary` on transcripts that must stay offline.
- **A non-local `OLLAMA_HOST`** sends indexed chunks and search queries to that server ([`internal/embed/ollama.go`](./internal/embed/ollama.go)).
- **A configured `--rerank-host` / `RECALL_RERANK_HOST`** sends the search query and top session excerpts (default 25) to that HTTP endpoint ([`internal/search/rerank.go`](./internal/search/rerank.go)).

Both servers receive that text only at the address you configure: a redirect to another scheme, host or port is refused. User info and query strings in these URLs are never printed or saved in the run history. Because a server can repeat them, its own error messages are hidden if the URL has any or if it redirected the request, and only the HTTP status is shown. Upgrading also removes such messages from runs saved by older versions.

**Local database sensitivity:** `~/.config/recall/index.db` stores **verbatim transcript text** (`chunks` + FTS5 mirror), paths, query history, pins, and cached summaries. `recall` keeps `~/.config/recall` at `0700` and DB/lock files at `0600` (existing installations are tightened automatically on open).

Delete everything `recall` created without touching your original transcripts:

```sh
rm -rf ~/.config/recall
```

---

## What is and isn't indexed

**Sources** (built-in paths, which may be symlinks; `XDG_CONFIG_HOME` is not honored):
- **Claude Code:** `~/.claude/projects/<encoded-cwd>/<session-uuid>.jsonl`
- **Codex CLI:** `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl[.zst]` and `~/.codex/archived_sessions/rollout-*.jsonl[.zst]` (prefers plain `.jsonl` when both exist side by side; reuses vectors on `.jsonl` to `.jsonl.zst` compression)
- **Antigravity (`agy`):** `~/.gemini/antigravity-cli/conversation_summaries.db` and `~/.gemini/antigravity/conversation_summaries.db`, plus `history.jsonl` beside each
- **Curated memory (`memory`):** `~/.claude/projects/*/memory/**/*.md` and `~/.codex/memories/**/*.md` (searchable in default search and `recall memory`, excluded from `recall list`)

**Indexed:**
- **Claude Code:** `user` and `assistant` `text` and `thinking` blocks; titles from `custom-title` (`/rename`), `ai-title`, `agent-name`, or first real user prompt.
- **Codex CLI:** `user` and `assistant` messages with per-line timestamps (forked rollouts keep their own first `session_meta` ID).
- **Antigravity:** titles, workspaces, timestamps, and user/agent text from `conversations_fts` (plus linked `history.jsonl` prompts it lacks). A conversation that is in both the CLI and desktop databases is merged into one session.

**Not indexed:**
- `tool_use` / `tool_result` blocks (search matches the conversation, not raw command output).
- Codex `developer` / `system` messages, `logs_2.sqlite`, and legacy pre-2025 `.json` files.
- Claude sub-agent files (`<session-id>/subagents/agent-*.jsonl`) and `*.mentes.jsonl` sidecars.
- Antigravity protobuf step payloads.

**Indexed but hidden by default:** non-interactive runs (`codex exec`, `claude -p`/SDK) and Codex/Antigravity subagent threads. Use `--include-exec` (search) or `--mode exec|all` (`list`).

---

## Config

| Env var | Default | Purpose |
|---|---|---|
| `RECALL_EMBED_MODEL` | index's recorded model, else `embeddinggemma` | Embedding model **at index time** (overridden by `--model`; supports `NAME@DIM`). |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama HTTP/HTTPS URL (bare hosts default to HTTP port `11434`). |
| `RECALL_RERANK_HOST` | unset (disabled) | Default `--rerank-host` HTTP `/v1/rerank` server URL. |
| `RECALL_RERANK_MODEL` | unset | Default `--rerank-model` sent to the reranker. |
| `RECALL_SUMMARY_TIMEOUT` | `3m` | Per-session timeout for `codex exec` during `recall summary` (Go duration, e.g. `90s`, `5m`). |

> **Why `RECALL_EMBED_MODEL` doesn't control search:** queries must be embedded with the same model as the stored vectors. Search precedence is `--model` → index's recorded model. Index precedence is `--model` → `$RECALL_EMBED_MODEL` → index's recorded model → `embeddinggemma`.

### Switching embedding models

Run `recall index --model <name>` to switch models incrementally: existing text stays in place while pending vectors are updated in resumable batches. Searches use the new model once its first batch is saved, so a mistyped or missing model leaves the current one in use. If Ollama is offline or you interrupt the run, the next plain `recall index` continues the switch. If the switch fails (exit `1`), repeat it with `--model`. Default for new indexes is `embeddinggemma` (768-dim, 300M — highest overall hybrid score in our 58-query eval, smaller DB, ~3× faster indexing); existing indexes inherit their recorded model automatically. `qwen3-embedding:0.6b` and Matryoshka `qwen3-embedding:4b@1024` / `4b@512` are also supported (see [`docs/embedding-models.md`](./docs/embedding-models.md)).

---

## Troubleshooting

- **`ollama unreachable at http://localhost:11434 (is it running?)`:** Start `ollama serve` (or check `OLLAMA_HOST`). Keyword search (`--mode lexical`, `--all`) works without Ollama.
- **`ollama /api/embed 404: model "embeddinggemma" not found`:** Run `ollama pull embeddinggemma`.
- **`index is empty — run 'recall index' first`:** Semantic/hybrid search needs an indexed model; run `recall index` and verify transcripts exist in the source directories above.
- **Search returns nothing for a session you know exists:** Check: (1) it's a `codex exec`/headless/subagent run (`--include-exec`) or the calling agent session (`--include-self`); (2) the text appeared only in tool output; (3) chunks are still pending embeddings (check stderr notes); (4) `--project` / `--since` filtered it out.
- **`recall: N chunks not yet embedded; newest sessions match by keyword only`:** Run `recall index` with Ollama running to finish pass 2.
- **`recall: N chunks matched by keyword only, because MODEL now returns vectors of another size`:** The model changed under the same name. Run the command it prints (`recall index`, with `--embed-exec` if exec sessions are affected), which checks this and embeds those chunks again.
- **First index is slow:** Expected (~15 chunks/s for `embeddinggemma` on Apple Silicon). Keyword search works as soon as pass 1 finishes.
- **Rebuild from scratch:** Schema migrations and parser upgrades run automatically on open/index, and the index is a derived artifact (except pins, summaries, and query log). To wipe and rebuild: `rm -rf ~/.config/recall && recall index`.

---

## Documentation

| Doc | What it covers |
|---|---|
| [`DESIGN.md`](./DESIGN.md) | Architecture, SQLite schema, incremental cursor design, and rejected alternatives (LanceDB, DuckDB, turbopuffer). |
| [`AGENTS.md`](./AGENTS.md) | Concise orientation for coding agents working on this repo: package map, `make check`, and hard invariants. |
| [`docs/embedding-models.md`](./docs/embedding-models.md) | Embedding model & cross-encoder reranker evaluation results (`embeddinggemma`, `qwen3-embedding`, `bge-m3`, `mxbai-rerank-base-v2`, `bge-reranker-v2-m3`). |
| [`docs/evaluating-embeddings-101.md`](./docs/evaluating-embeddings-101.md) | Beginner-friendly guide to embeddings, Recall@k, MRR, and benchmarking search. |
| [`eval/`](./eval/) | Query harness (`run.py`), fixture format, and results (gold IDs reference the author's private corpus; substitute your own IDs to benchmark locally). |
| [`RELEASE.md`](./RELEASE.md) | How a release is built on GitHub Actions, published and put in the Homebrew tap. |

## Roadmap & related

- **Roadmap:** `--full` to print matching transcript spans and click-through open logging for self-labeling evals.
- **Related:** [recall-app](https://github.com/ramsrib/recall-app) is a macOS desktop session manager built directly on top of `recall` (`list`, `pin`, `summary --cached-only`, `resume`).

## Security

Report a security problem privately, not in a public issue: see
[SECURITY.md](SECURITY.md).

## License

MIT (see [`LICENSE`](./LICENSE)).
