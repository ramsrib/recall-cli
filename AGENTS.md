# AGENTS.md — recall-cli

Local-first semantic + full-text search and session manager for **Claude Code**, **Codex**, and **Google Antigravity (`agy`)** session history. Single pure-Go binary backed by SQLite (`~/.config/recall/index.db`) and local Ollama embeddings.

## Verification

Run before finishing any change:

```sh
make check          # gofmt check, go vet, go test, and darwin/linux cross-compile check
make test-race      # full suite with -race (slower due to subprocess lock/signal tests)
```

## Repo layout

- `main.go` — `cli` runner (`run(args) int`), dispatch (incl. `memory` shorthand), `search` (incl. `--rerank-*`), `log`, `splitArgs`, `parseSince`, caller-session exclusion. **Keep `package main` at repo root** so `go install github.com/ramsrib/recall-cli@latest` continues to work.
- `index_cmd.go` — `recall index` (incl. `--embed-exec`) and `recall index --history` orchestration, model inheritance, run summary.
- `progress.go` — TTY/line progress renderer and formatting helpers.
- `lock_unix.go` — Unix-only `flock`, `isTerminal`, `termWidth` (`//go:build unix`).
- `sessions_cmd.go` — `list`, `pin`/`unpin`, `resume`, and registry lookup.
- `summary_cmd.go` — `recall summary` batch worker pool and `codex exec --ephemeral` wrapper.
- `internal/adapter/` — source constants (`SourceClaude`, `SourceCodex`, `SourceAgy`, `SourceMemory`), `Discover()` (tracks incomplete scans per source), `OpenSession`, `ParseFrom` with append cursors, linear-time boilerplate cleaner (`clean.go`), curated memory indexing (`memory.go`), zstd-compressed Codex rollouts, Antigravity SQLite snapshots merged per conversation, title derivation (`title.go`), and headless/subagent mode detection (`mode.go`).
- `internal/embed/` — Ollama `/api/embed` client, `model@dim` Matryoshka specs, model-aware conditioning (Qwen3, EmbeddingGemma, Snowflake Arctic, bge/nomic), defensive L2 normalization, 10s query timeout vs 5m batch timeout.
- `internal/safehttp/` — HTTP client shared by `embed` and `search/rerank.go` (redirects stay on the configured server, and nothing it answers is shown if its URL has credentials or after a redirect) and credential-free URLs for output and run history.
- `internal/index/` — two-pass incremental indexer (`index.go`: text pass with `currentParseVersion`, then resumable interactive-first embedding batches; `chunk.go`: boundary-aware 1,600-rune chunking + short-turn pairing) and `RefreshSessions` (`sessions.go`).
- `internal/search/` — streaming zero-alloc semantic cosine (`search.go`), query parser (`query.go`), multi-column Porter FTS5 + `summaries_fts` lexical, chunk-level tiered RRF + MaxP session collapse (`sessions.go`), query-centered snippets (`snippet.go`), `--all` session intersection, and HTTP / RRF-blended `Reranker` (`rerank.go`).
- `internal/store/` — SQLite store split by concern: `store.go` (open/WAL read snapshots/meta/counts/vector codec), `schema.go` (DDL + non-blocking FTS5/`summaries_fts`/`files.mode` migrations), `chunks.go` (manifest, writes/vector reuse, SQL `mode`-filtered search & summary queries), `vectors.go` (streaming `ScanEmbeddings` + `RowsByIDs` late hydration), `embeddings.go` (interactive-first pending batches, locked repair), `models.go` (current and requested model, embedding scope, changed vector sizes), `sessions.go` (registry, pins, summaries), `runs.go` (run checkpoints/history), `queries.go` (query log).
- `json_contract_test.go` — enforces `snake_case` JSON key sets and `[]` (never `null`) empty lists across every JSON command.
- `scripts/release.sh` — cross-compiles with `CGO_ENABLED=0` and `-trimpath`, runs `go vet`/`go test`, packages, uploads a draft release, tags and publishes it, then bumps the Homebrew formula (`scripts/bump-formula.sh`). `make release` runs it on GitHub Actions (`.github/workflows/release.yml`, RELEASE.md).

## Hard invariants

- **Pure Go (`CGO_ENABLED=0`):** never add cgo dependencies. Keep `darwin/{arm64,amd64}` and `linux/{amd64,arm64}` building cleanly.
- **External JSON contract:**
  - All JSON keys and enum values are `snake_case` (enforced by `json_contract_test.go`).
  - Empty list outputs MUST serialize as `[]`, never `null`.
  - Stdout is clean JSON (unless `--pretty`); all progress, warnings, and errors go to stderr.
  - Use typed structs with `json` tags for CLI responses, not ad-hoc `map[string]any`.
  - Exit codes: `0` ok, `1` runtime error (including output that could not be written), `2` usage/flag error, `75` index lock held (`EX_TEMPFAIL`), `130` interrupted (SIGINT/SIGTERM).
  - Downstream consumers (`recall-app`, `recall-reindex`, and the `recall` skill) parse CLI JSON and stderr summary lines (`^(done|stopped|failed) in |^recall: `) — never rename or break shipped keys/formats without checking them first.
- **Privacy boundaries:** only `recall summary` (pipes up to 48k runes to `codex exec --ephemeral`), a non-local `OLLAMA_HOST`, or a configured `--rerank-host` / `RECALL_RERANK_HOST` may send transcript text off-machine. Keep `~/.config/recall` at `0700` and DB/lock files at `0600`. Send to those servers only through `internal/safehttp`, and never print or save a host URL, or text or errors from those servers, that have not been through it (`Describe`, `Error`).
- **SQLite concurrency & safety:**
  - Open writable stores with `_txlock=immediate`, `busy_timeout=5000`, `SetMaxOpenConns(1)`, and WAL mode.
  - `recall index` holds an exclusive `flock` on `index.lock`; locked repairs (`RepairEmptyEmbeddings`, `InterruptAbandonedIndexRuns`) run only under that lock, never on read/search open.
  - Never prune indexed files or registry rows for a source whose `Discover()` scan hit a non-`ENOENT` error.
- **Test hygiene:** use `runRecall(t, ...)` (in-process) for CLI flag/validation/JSON tests and `recallCLI(t, ...)` (subprocess) when testing `flock`, signals, or child processes. Never put personal session IDs or `/Users/` paths in tests or release binaries.
