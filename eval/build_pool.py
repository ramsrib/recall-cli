#!/usr/bin/env python3
"""Build a blind candidate pool for local retrieval evaluation.

For a curated list of real queries (drawn from `queries` in index.db), runs
four independent candidate generators:
  1. recall --mode semantic
  2. recall --mode lexical
  3. recall --all
  4. direct SQLite search on session titles + raw chunk substring/token matches
     (so sessions missed by current recall bugs — e.g. path queries, quoted
     phrases, title-only matches — still enter the pool!)

Outputs a shuffled, blind JSON pool where each candidate carries only its
session metadata and top query-matching excerpts (never which retriever found
it or at what rank).
"""
import argparse
import json
import os
import random
import re
import sqlite3
import subprocess
import sys

# Generic synthetic example queries used only if --queries is not provided.
# For real local evaluation, pass --queries eval/local_queries.json (gitignored).
EXAMPLE_QUERIES = [
    {"category": "conceptual", "query": "why we chose sqlite over a dedicated vector database"},
    {"category": "exact", "query": "internal/search/sessions.go"},
]


def run_recall(binary, home, args):
    env = {"HOME": home, "PATH": os.environ.get("PATH", "")}
    if "OLLAMA_HOST" in os.environ:
        env["OLLAMA_HOST"] = os.environ["OLLAMA_HOST"]
    p = subprocess.run([binary] + args, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        return []
    try:
        return json.loads(p.stdout or "[]")
    except json.JSONDecodeError:
        return []


def sql_candidates(conn, query, limit=10):
    """Independent SQL candidate finder: quoted phrases, exact substrings, title matches, rare tokens."""
    found = []
    seen = set()

    def add_rows(rows):
        for sid, src, path in rows:
            if sid and (src, sid) not in seen:
                seen.add((src, sid))
                found.append((src, sid, path))

    # 1. Exact quoted phrases or path-like tokens via LIKE on interactive sessions
    phrases = re.findall(r'"([^"]+)"', query)
    path_tokens = [w.strip('",.') for w in query.split() if ("/" in w or "_" in w or "." in w) and len(w) >= 5]
    for pat in phrases + path_tokens:
        like = f"%{pat}%"
        rows = conn.execute(
            """SELECT DISTINCT c.session_id, c.source, c.file_path
               FROM chunks c JOIN sessions s ON c.file_path = s.path
               WHERE s.mode = 'interactive' AND c.text LIKE ?
               LIMIT ?""",
            (like, limit),
        ).fetchall()
        add_rows(rows)

    # 2. Title match on top non-stopword tokens
    stop = {"the", "and", "for", "with", "that", "this", "from", "into", "what", "how", "why", "are", "not", "was", "were", "can", "you", "our", "all", "about"}
    toks = [t for t in re.split(r"[^A-Za-z0-9]+", query) if len(t) >= 3 and t.lower() not in stop]
    if toks:
        # Score sessions by how many tokens match title or project
        conds = " + ".join(["(CASE WHEN lower(COALESCE(title,'') || ' ' || COALESCE(project,'')) LIKE ? THEN 1 ELSE 0 END)" for _ in toks])
        params = [f"%{t.lower()}%" for t in toks]
        rows = conn.execute(
            f"""SELECT session_id, source, path FROM sessions
                WHERE mode = 'interactive' AND ({conds}) >= ?
                ORDER BY ({conds}) DESC, last_ts DESC LIMIT ?""",
            params + [min(2, len(toks))] + params + [limit],
        ).fetchall()
        add_rows(rows)

    # 3. Split-delimiter FTS AND/OR fallback for rare tokens
    if toks:
        # Pick up to 4 longest tokens for a focused FTS check
        rare = sorted(set(toks), key=len, reverse=True)[:4]
        fts_q = " AND ".join(f'"{t}"' for t in rare[:3])
        try:
            rows = conn.execute(
                """SELECT c.session_id, c.source, c.file_path
                   FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid
                   JOIN sessions s ON c.file_path = s.path
                   WHERE chunks_fts MATCH ? AND s.mode = 'interactive'
                   ORDER BY bm25(chunks_fts) LIMIT ?""",
                (fts_q, limit),
            ).fetchall()
            add_rows(rows)
        except sqlite3.OperationalError:
            pass

    return found[:limit]


def extract_excerpts(conn, source, session_id, query, max_excerpts=2):
    """Pull session metadata and best matching excerpts for blind judging."""
    row = conn.execute(
        """SELECT path, project, title, first_ts, last_ts, msg_count, mode
           FROM sessions WHERE source=? AND session_id=? ORDER BY last_ts DESC LIMIT 1""",
        (source, session_id),
    ).fetchone()
    if not row:
        return None
    path, project, title, first_ts, last_ts, msg_count, mode = row
    if mode != "interactive":
        return None

    # Gather tokens to score chunks inside this session
    toks = [t.lower() for t in re.split(r"[^A-Za-z0-9]+", query) if len(t) >= 3]
    phrases = [p.lower() for p in re.findall(r'"([^"]+)"', query)]

    chunks = conn.execute(
        "SELECT id, role, text FROM chunks WHERE file_path=? ORDER BY id", (path,)
    ).fetchall()
    if not chunks:
        return None

    # Score each chunk by distinct token coverage + phrase hit (skip obvious AGENTS.md boilerplate)
    scored = []
    for cid, role, text in chunks:
        low = text.lower()
        if "# agents.md instructions" in low[:120] or "<instructions>" in low[:120] or "<recommended_plugins>" in low[:120]:
            continue
        score = sum(3 for p in phrases if p in low)
        score += sum(1 for t in set(toks) if t in low)
        scored.append((score, cid, role, text))

    scored.sort(key=lambda x: (-x[0], x[1]))
    excerpts = []
    for sc, cid, role, text in scored[:max_excerpts]:
        # Center snippet around first matched token/phrase
        low = text.lower()
        pos = -1
        for needle in phrases + sorted(toks, key=len, reverse=True):
            idx = low.find(needle)
            if idx != -1:
                pos = idx
                break
        if pos == -1:
            snip = text[:500]
        else:
            start = max(0, pos - 160)
            end = min(len(text), pos + 360)
            snip = ("…" if start > 0 else "") + text[start:end] + ("…" if end < len(text) else "")
        snip = " ".join(snip.split())
        excerpts.append({"role": role, "text": snip[:520]})

    return {
        "session_prefix": session_id[:8],
        "session_id": session_id,
        "source": source,
        "project": os.path.basename(project or "") or (project or ""),
        "title": title or "",
        "msg_count": msg_count or 0,
        "excerpts": excerpts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", default=os.environ["HOME"])
    ap.add_argument("--bin", default="recall")
    ap.add_argument("--queries", default="eval/local_queries.json",
                    help="JSON file with {\"queries\": [{\"category\", \"query\"}, ...]}")
    ap.add_argument("--out", default="eval/local_pool.json")
    ap.add_argument("--per-retriever", type=int, default=8)
    ap.add_argument("--max-candidates", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if os.path.exists(args.queries):
        queries = json.load(open(args.queries))["queries"]
    else:
        print(f"warning: {args.queries} not found; using {len(EXAMPLE_QUERIES)} synthetic example queries", file=sys.stderr)
        queries = EXAMPLE_QUERIES

    db_path = os.path.join(args.home, ".config", "recall", "index.db")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rng = random.Random(args.seed)

    pooled = []
    for idx, item in enumerate(queries, 1):
        q = item["query"]
        cat = item["category"]
        print(f"[{idx}/{len(queries)}] pooling: {q[:65]}", file=sys.stderr)

        lists = []
        for mode_args in (
            ["--mode", "semantic", "--limit", str(args.per_retriever), q],
            ["--mode", "lexical", "--limit", str(args.per_retriever), q],
            ["--all", "--limit", str(args.per_retriever), q],
        ):
            lists.append([(r.get("source", ""), r.get("session_id", "")) for r in run_recall(args.bin, args.home, mode_args)])
        lists.append([(src, sid) for src, sid, _ in sql_candidates(conn, q, limit=args.per_retriever)])

        # Round-robin merge so every retriever gets fair representation in the budget.
        cand_keys = []
        seen = set()
        max_len = max((len(lst) for lst in lists), default=0)
        for pos in range(max_len):
            for lst in lists:
                if pos < len(lst):
                    src, sid = lst[pos]
                    if sid and (src, sid) not in seen:
                        seen.add((src, sid))
                        cand_keys.append((src, sid))

        candidates = []
        for src, sid in cand_keys:
            info = extract_excerpts(conn, src, sid, q)
            if info:
                candidates.append(info)
            if len(candidates) >= args.max_candidates:
                break

        rng.shuffle(candidates)
        pooled.append({
            "id": idx,
            "category": cat,
            "query": q,
            "candidates": candidates,
        })

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"queries": pooled}, f, indent=2)
    total_cands = sum(len(p["candidates"]) for p in pooled)
    print(f"wrote {args.out}: {len(pooled)} queries, {total_cands} blind candidates", file=sys.stderr)


if __name__ == "__main__":
    main()
