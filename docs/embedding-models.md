# Embedding models: `bge-m3` vs `qwen3-embedding:0.6b`

recall's semantic ranking is only as good as the local embedder behind it. Both models below
are **drop-in for recall's schema** — they emit **1024-dim** vectors, so switching is just a
re-index (now incremental and per-file; see [`../DESIGN.md`](../DESIGN.md) → *Model
tracking and compatibility*). This doc compares the two candidates and records what we'd need to pick between them
**with data** rather than vibes.

> **New to embeddings / retrieval metrics?** Read
> [`evaluating-embeddings-101.md`](./evaluating-embeddings-101.md) first — it explains what an
> embedding is, how a search benchmark works, and what Recall@k / MRR mean, then comes back here for
> the numbers.

> **Status: measured (2026-05-31).** Ran a 22-query labeled eval over both models indexed on the
> full corpus, each with its own recommended prompt recipe. **`qwen3-embedding:0.6b` ranks the
> right session first more often** (Recall@1 0.82 vs 0.73, MRR 0.87 vs 0.79 semantic) at **~2×
> the indexing cost** and comparable query latency. Both find the answer within the top 5 equally
> often. See [Results](#results). N is small — treat the edge as suggestive, not proven.

## TL;DR

- **`qwen3-embedding:0.6b` is the current default** (switched 2026-05-31 after the eval below). Same
  1024 dims as bge-m3 (so same cosine cost and memory), a newer architecture, 4× the context window,
  and instruction-aware queries.
- **`bge-m3` is the previous default** — mature, well-understood, strong on mixed
  code+prose+multilingual content, and ~2× faster to index. Still a fine choice via `--model bge-m3`.
- **Measured verdict:** on our own data `qwen3-embedding:0.6b` wins on top-1 precision and MRR in
  both modes; the two tie on Recall@5/@10. It costs ~2× the indexing time (one-time / incremental)
  but is a smaller model on disk and queries just as fast. **Switched the default — but N is small,
  so confirm with a larger eval.** Numbers and method in [Results](#results).

## Comparison

| | `bge-m3` | `qwen3-embedding:0.6b` |
|---|---|---|
| Vendor / year | BAAI, 2024 | Alibaba Qwen, 2025 |
| Params | ~560M (XLM-RoBERTa-large) | ~600M |
| **Output dim** | **1024** (fixed) | **1024** ✓ verified (Matryoshka — truncatable down to 32) |
| Max context | 8,192 tokens | 32,768 tokens |
| Multilingual | Yes (100+ langs) | Yes (100+ langs) |
| Query conditioning | static prefix (`search_query:`) | **instruction-aware** (`Instruct: {task}\nQuery: …`) |
| Extra retrieval modes | dense + sparse + ColBERT multi-vector¹ | dense only |
| On *our* corpus² | R@1 0.73 · MRR 0.79 (semantic) | **R@1 0.82 · MRR 0.87** (semantic) |
| Model size on disk | 1.2 GB | **639 MB** |
| Index throughput (this Mac) | **~9.7 chunks/s** | ~4.9 chunks/s |
| Pulls cleanly in Ollama | `ollama pull bge-m3` | `ollama pull qwen3-embedding:0.6b` |

¹ recall only uses the **dense** vector from bge-m3; its sparse/ColBERT modes aren't wired up.
² Measured on a 22-query labeled set over the full corpus (2026-05-31) — see [Results](#results).

### Why the dims matching matters here

recall does **brute-force cosine in Go** over every candidate vector. Both models are 1024-dim, so:

- index size, RAM, and per-query cosine cost are **identical** between them, and
- switching requires **no schema change** — only a re-embed.

A larger model (e.g. `qwen3-embedding:4b` at 2560-dim or `:8b` at 4096-dim) would raise quality
but also inflate the index and slow every brute-force scan proportionally. For recall's
local-first, no-ANN design, **staying at 1024 dims is the constraint that makes `0.6b` the right
size class to compare against bge-m3** — not the bigger Qwen variants.

## Prompt conditioning is model-aware (this was the fairness blocker)

The two model families want different asymmetric-retrieval recipes, and using the wrong one
measurably hurts:

| Family | Documents | Queries |
|---|---|---|
| bge / nomic | `"search_document: " + text` | `"search_query: " + text` |
| Qwen3-Embedding | **bare** — no prefix | `"Instruct: <task>\nQuery: " + text` |

An earlier version of recall hardcoded the bge prefixes for every model, which would have
under-sold qwen3 in any head-to-head. **That is fixed:** `internal/embed/ollama.go` now picks
the recipe per model (`docInput` / `queryInput`, keyed off `Client.Model`), so each model is
embedded and queried with its own convention.

The results below were produced **after** that fix — each model got its own recipe. Any claim
elsewhere in this doc's history that model-aware prompting is "still TODO" is obsolete.

Still open: bge-m3 doesn't strictly *need* its prefixes, and nobody has tested whether it does
better without them. See [What would make this conclusive](#what-would-make-this-conclusive).

---

## Smoke test: mechanics verified

Before the eval, a single session was indexed under `qwen3-embedding:0.6b` in an isolated
`$HOME` to confirm the per-model tracking in `internal/{store,index,search}` actually works
with this model. **This validated plumbing, not retrieval quality.**

| Check | Result |
|---|---|
| Output dimension | **1024** (4096-byte float32 blobs) — confirmed drop-in, no schema change |
| Embeddings non-degenerate | relevant query cosine **0.81** vs off-topic **0.40** — meaningfully discriminating |
| Per-model storage | `chunks.embed_model` / `files.embed_model` = `qwen3-embedding:0.6b` as expected |
| Query-time gating | querying with `--model bge-m3` against a qwen3-only index → **0 results + exclusion note** |
| Incremental switch | re-index same model → *skipped*; switch model → *1 re-embedded (model change)* |

This says nothing about whether qwen3 *ranks better* than bge-m3 on real queries. That needs
the labeled eval below. (The smoke test predates the model-aware conditioning fix, so it
embedded qwen3 with the bge-style prefix — irrelevant for a plumbing check, but it means the
cosine numbers above aren't qwen3 at its best.)

---

## Results

> **These numbers are not independently reproducible.** They were measured on a private
> transcript corpus, and `eval/fixture.json`'s gold answers are session ids from it. The
> method is reusable; the scores are a documented decision, not a public benchmark. See
> [Reproduce](#reproduce).

Both models indexed over the same corpus — on the order of **10k chunks across a couple of
hundred sessions** — each embedded with **its own recommended recipe** (bge:
`search_document:`/`search_query:` prefixes; qwen3: bare documents + `Instruct:` queries).
Evaluated on a **22-query labeled set** ([`eval/fixture.json`](../eval/fixture.json)) of
natural-language queries paraphrased from known sessions; a query "hits" if a gold session
lands in the top *k*.

### Retrieval quality

| model | mode | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bge-m3 | semantic | 0.73 | 0.91 | 0.95 | 0.793 |
| **qwen3-embedding:0.6b** | semantic | **0.82** | 0.91 | 0.95 | **0.869** |
| bge-m3 | hybrid | 0.73 | 0.91 | 0.95 | 0.808 |
| **qwen3-embedding:0.6b** | hybrid | **0.77** | 0.91 | 0.95 | **0.825** |

- **qwen3 puts the right session at #1 more often** (+9 pts R@1 semantic, +4 hybrid) and has higher
  MRR in both modes. **Recall@5 and @10 are identical** — both models find the answer within the
  first few results equally well; qwen3's edge is purely in *ordering* the top of the list.
- Hybrid narrows qwen3's lead (BM25 carries part of the signal, as predicted).
- **One shared miss**: "broken homebrew formula upgrades…" — neither model ranked the gold session
  in the top 30. Same failure for both, so it's a corpus/ambiguity issue, not a model difference.

### Cost

| | bge-m3 | qwen3-embedding:0.6b |
|---|---|---|
| Index throughput (256-chunk batch, warm) | ~9.7 chunks/s | ~4.9 chunks/s (**~2× slower**) |
| Full re-embed of the eval corpus (~10k chunks) | — | ~21 min |
| Query latency (p50, embed + brute-force cosine) | ~250–300 ms | ~240–275 ms (comparable) |
| Model size on disk | 1.2 GB | 639 MB |
| Index size | identical — both 1024-dim float32 | identical |

Indexing is the only place qwen3 costs more, and it's one-time / incremental (per-file; see
`DESIGN.md`). Query-time cost is dominated by the brute-force cosine scan, which is identical at
1024 dims, so day-to-day search feels the same.

### Recommendation — adopted

**`qwen3-embedding:0.6b` is the default** (`embed.DefaultModel` in
`internal/embed/ollama.go`). It ranks better where it matters for both an agent and a human
(the *first* result), queries just as fast, and is a smaller model on disk; the only cost is a
slower one-time re-index. **Caveat: N=22 is small** — the R@1 gap is 2 flipped queries — so this
is a directional result consistent with public benchmarks, not a proven one. Revisit with a
larger eval (below). To go back: `--model bge-m3`.

### Reproduce

⚠️ **You cannot reproduce the scores above, and neither can anyone but the original author.**
The gold answers in `eval/fixture.json` are session-id prefixes from a *private* transcript
corpus. `eval/run.py` scores a query by checking whether one of those ids appears in the ranked
results — against your index, none of them exist, so every query scores zero. This is a
structural property of the fixture, not a bug.

What *is* reusable is the method. To run the same comparison on **your own** corpus:

```sh
# 1. Replace eval/fixture.json with your own queries + gold session ids.
#    Get ids from your index:  recall "<a topic you remember>" --pretty
#    Each entry: { "query": "...", "gold": ["<8-hex session-id prefix>", ...] }

# 2. Index each model over the same corpus (separate $HOME → separate index DB).
#    Your live index is presumably qwen3; build a bge-m3 copy under a throwaway HOME.
EVAL=/tmp/recall-bge; mkdir -p "$EVAL"
ln -s ~/.claude "$EVAL/.claude"; ln -s ~/.codex "$EVAL/.codex"
HOME="$EVAL" recall index --model bge-m3

# 3. Run the eval (Recall@k, MRR, p50 latency) across both.
python3 eval/run.py --bge-home "$EVAL" --qwen-home "$HOME" --modes semantic hybrid
```

A genuinely public benchmark would need a shareable corpus of transcripts. There isn't one, and
building it is real work — which is exactly why the numbers above should be read as "the author
checked, on their data" rather than as a result you should trust on faith.

### What would make this conclusive

- [x] **Bigger labeled set** (50–100 queries) drawn from real logged queries (`queries` table) and
      blindly pooled + graded — completed in the [2026-12 follow-up](#2026-12-follow-up-58-real-queries-4-models--cross-encoder-reranking) below.
- [x] **nDCG@10** and per-category slicing (`conceptual`, `exact`, `personal_ops`) — completed below.
- [ ] **Click-through / open logging** — if recall ever logs *which result you opened* after a
      search, that selection becomes an implicit relevance label with no manual judging.
- [ ] Re-test `bge-m3` with its best query recipe too (it currently uses the shipped prefixes; a
      bare-text or instruction variant might move its numbers).

---

## 2026-12 follow-up: 58 real queries, 4 models & cross-encoder reranking

After overhauling index hygiene (boilerplate stripping, interactive-only default embeddings,
boundary-aware 1,600-rune chunking), multi-column Porter FTS5, chunk-level tiered RRF with MaxP
session collapse, and streaming zero-alloc vector scanning, we re-evaluated four Ollama embedding
models and two cross-encoder rerankers on a **58-query graded fixture** (`0/1/2` relevance) built
from real logged searches pooled blindly across four retrievers:

- **26 `conceptual`** (natural-language / paraphrased questions)
- **19 `exact`** (identifiers, file paths, env vars, error strings)
- **13 `personal_ops`** (short operational / personal lookups)

All four models were evaluated on the exact same **57,352 interactive session chunks** (vs. the
legacy pre-hygiene baseline index of 314,194 embedded chunks / 2,330 MB). As with the 2026-05
eval, the gold labels come from a private corpus and are not reproducible outside it; the harness
(`eval/run.py`, `eval/build_pool.py`) is reusable on any local corpus.

### Embedding models (no reranker)

| Model | Dims | DB size | Mode | R@1 | R@5 | R@10 | MRR | nDCG@10 | p50 ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Baseline v0 (`qwen3-embedding:0.6b`, old pipeline) | 1024 | 2,330 MB | semantic | 0.690 | 0.897 | 0.914 | 0.786 | 0.753 | 10,726 |
| `qwen3-embedding:0.6b` (previous default) | 1024 | 550 MB | semantic | 0.672 | 0.931 | 0.948 | 0.785 | 0.762 | 1,117 |
| **`embeddinggemma`** (300M, **new default**) | **768** | **508 MB** | semantic | 0.690 | **0.983** | **1.000** | 0.802 | 0.792 | 1,086 |
| **`qwen3-embedding:4b@1024`** | 1024 | 542 MB | semantic | **0.707** | 0.948 | 0.983 | **0.815** | **0.809** | 1,158 |
| `qwen3-embedding:4b@512` (Matryoshka) | **512** | **484 MB** | semantic | 0.672 | 0.948 | 0.983 | 0.793 | 0.787 | **998** |
| Baseline v0 (`qwen3-embedding:0.6b`, old pipeline) | 1024 | 2,330 MB | hybrid | 0.879 | 0.983 | 1.000 | 0.928 | 0.913 | 12,137 |
| `qwen3-embedding:0.6b` (previous default) | 1024 | 550 MB | hybrid | 0.828 | **1.000** | **1.000** | 0.904 | 0.894 | 1,332 |
| **`embeddinggemma`** (300M, **new default**) | **768** | **508 MB** | hybrid | **0.862** | **1.000** | **1.000** | **0.927** | **0.904** | **1,286** |
| `qwen3-embedding:4b@1024` | 1024 | 542 MB | hybrid | 0.828 | **1.000** | **1.000** | 0.902 | 0.891 | 1,481 |
| `qwen3-embedding:4b@512` (Matryoshka) | **512** | **484 MB** | hybrid | 0.810 | **1.000** | **1.000** | 0.897 | 0.887 | 1,296 |

- **`embeddinggemma` is the best overall embedding model without a reranker:** half the parameter
  count of `qwen3-embedding:0.6b` (300M vs. 600M), 768 dims (508 MB DB, 4.6× smaller than
  baseline), ~3× faster indexing, **57/58 Recall@5 and 58/58 Recall@10 in semantic-only**, and
  **+3.4 pts hybrid R@1 / +2.3 pts MRR** over `qwen3-embedding:0.6b` at **1.29s p50** (9.4× faster
  than baseline).
- **`qwen3-embedding:4b@1024`** leads in pure semantic-only (`0.707` R@1, `0.815` MRR, `0.809`
  nDCG@10), especially on conceptual queries (`0.833` MRR), while **`4b@512`** preserves most of
  that gain in a 484 MB DB and sub-second semantic search (`998 ms` p50).
- **`embeddinggemma` is now `embed.DefaultModel`** for new indexes. Existing indexes automatically
  inherit their recorded `meta.embed_model` (so `qwen3-embedding:0.6b` users are unaffected until
  they explicitly switch):

```sh
ollama pull embeddinggemma
recall index --model embeddinggemma
```

### Cross-encoder reranking (`--rerank-host`, `--rerank-top 15`, CUDA RTX 3060)

Tested `BAAI/bge-reranker-v2-m3` and `mixedbread-ai/mxbai-rerank-base-v2` behind a local `/v1/rerank`
FastAPI server in both `--rerank-fusion pure` (reranker order) and `--rerank-fusion rrf` (equal
RRF blend with retrieval order, retrieval wins ties):

| Retriever + Reranker | Mode | R@1 | R@5 | R@10 | MRR | nDCG@10 | p50 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| `embeddinggemma` + `bge-reranker-v2-m3` (`rrf`) | semantic | **0.776** | 0.966 | **1.000** | **0.863** | 0.836 | 1,201 |
| `embeddinggemma` + `mxbai-rerank-base-v2` (`rrf`) | semantic | **0.776** | 0.966 | **1.000** | 0.856 | **0.837** | 1,292 |
| `qwen3-embedding:4b@1024` + `bge-reranker-v2-m3` (`rrf`) | semantic | 0.741 | **0.983** | 0.983 | 0.840 | 0.832 | 1,258 |
| `qwen3-embedding:0.6b` + `bge-reranker-v2-m3` (`rrf`) | hybrid | 0.845 | 1.000 | 1.000 | 0.920 | 0.907 | 1,598 |
| `qwen3-embedding:0.6b` + `mxbai-rerank-base-v2` (`rrf`) | hybrid | 0.845 | 1.000 | 1.000 | 0.912 | 0.913 | 1,793 |
| `embeddinggemma` + `mxbai-rerank-base-v2` (`pure`) | hybrid | 0.862 | 1.000 | 1.000 | 0.928 | 0.900 | 1,668 |
| **`embeddinggemma` + `mxbai-rerank-base-v2` (`rrf`)** | hybrid | **0.879** | **1.000** | **1.000** | **0.935** | **0.915** | 1,719 |

- **`--rerank-fusion rrf` consistently beats `pure`** across every model and reranker pairing tested
  (+1.7 to +3.5 pts hybrid R@1 and higher MRR/nDCG@10), because blending preserves strong multi-signal
  retrieval ordering when a single representative excerpt is ambiguous.
- **`embeddinggemma` + `mxbai-rerank-base-v2` (`--rerank-fusion rrf`)** achieved the highest hybrid
  scores overall (**0.879 R@1**, **1.000 R@5**, **0.935 MRR**, **0.915 nDCG@10**, 13/13 on
  `personal_ops`) at **1.72s p50** (7.1× faster than baseline) and **508 MB DB**.
- In semantic-only mode, RRF reranking on `embeddinggemma` jumped **+8.6 pts R@1 (`0.690 → 0.776`)**
  and **+6.1 pts MRR (`0.802 → 0.863`)** for ~115–205 ms extra latency.
