#!/usr/bin/env python3
"""Evaluate recall search quality and latency on a labeled query fixture.

Supports both binary fixtures (`{"query", "gold": [...]}`) and graded fixtures
(`{"query", "category", "grades": {"<session_prefix>": 2, ...}}`), multiple
targets (`--target name=home[:model[:bin]]`), per-category breakdowns, and
diffing against a baseline JSON (`--compare`).

Usage examples:
  # Single target (e.g. current local recall binary & index)
  python3 eval/run.py --fixture eval/local_fixture.json \
    --target baseline="$HOME" --modes lexical semantic hybrid \
    --out eval/runs/baseline.json

  # Compare against saved baseline
  python3 eval/run.py --fixture eval/local_fixture.json \
    --target "v1=/tmp/recall-v1||./recall" --modes lexical semantic hybrid \
    --compare eval/runs/baseline.json --out eval/runs/v1.json

  # Legacy two-model mode (backwards compatible)
  python3 eval/run.py --bge-home "$HOME" --qwen-home /tmp/recall-eval
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict

LIMIT = 30  # how deep we look for gold sessions


FALLBACK_MARKERS = (
    "falling back to lexical",
    "rerank failed",
    "reranking failed",
)


def search(binary, home, model, mode, query, extra_args=None):
    """Return (ordered session-id prefixes, wall-clock seconds, error_or_none)."""
    cmd = [binary, "--mode", mode, query, "--limit", str(LIMIT)]
    if model:
        cmd += ["--model", model]
    if extra_args:
        cmd += extra_args
    env = {"HOME": home, "PATH": os.environ.get("PATH", "")}
    for key in ("OLLAMA_HOST", "RECALL_EMBED_MODEL", "RECALL_RERANK_MODEL", "RECALL_RERANK_HOST"):
        if key in os.environ:
            env[key] = os.environ[key]
    t0 = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, text=True, env=env)
    dt = time.perf_counter() - t0
    stderr = out.stderr.strip()
    if out.returncode != 0:
        err = stderr[:200]
        print(f"  ! {binary} failed ({mode}): {err}", file=sys.stderr)
        return [], dt, err
    low_err = stderr.lower()
    for marker in FALLBACK_MARKERS:
        if marker in low_err:
            err = f"fallback warning: {stderr[:200]}"
            print(f"  ! {binary} degraded ({mode}): {err}", file=sys.stderr)
            return [], dt, err
    try:
        rows = json.loads(out.stdout or "[]")
    except json.JSONDecodeError as e:
        print(f"  ! bad JSON output: {e}", file=sys.stderr)
        return [], dt, str(e)
    return [r["session_id"][:8] for r in rows], dt, None


def query_grades(item):
    """Return dict[prefix -> grade(int)] and set of primary gold prefixes."""
    if "grades" in item and item["grades"]:
        grades = {k[:8]: int(v) for k, v in item["grades"].items() if int(v) > 0}
        max_g = max(grades.values(), default=0)
        gold = {k for k, v in grades.items() if v == max_g} if max_g > 0 else set()
        return grades, gold
    gold = {g[:8] for g in item.get("gold", [])}
    return {g: 2 for g in gold}, gold


def dcg_at_k(rels, k=10):
    total = 0.0
    for i, r in enumerate(rels[:k]):
        if r > 0:
            total += (2**r - 1) / math.log2(i + 2)
    return total


def ndcg_at_k(order, grades, k=10):
    if not grades:
        return 0.0
    ideal = sorted(grades.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    actual = [grades.get(sid, 0) for sid in order[:k]]
    return dcg_at_k(actual, k) / idcg


def gold_rank(order, gold):
    ranks = [i + 1 for i, sid in enumerate(order) if sid in gold]
    return min(ranks) if ranks else None


def percentile(values, pct):
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * pct
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def aggregate_metrics(per_query):
    n = len(per_query)
    if n == 0:
        return {
            "n": 0, "recall_at_1": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0,
            "mrr": 0.0, "ndcg_at_10": 0.0, "p50_latency_ms": 0.0, "p95_latency_ms": 0.0,
        }
    hits1 = sum(1 for r in per_query if r["rank"] is not None and r["rank"] <= 1)
    hits5 = sum(1 for r in per_query if r["rank"] is not None and r["rank"] <= 5)
    hits10 = sum(1 for r in per_query if r["rank"] is not None and r["rank"] <= 10)
    rrs = [0.0 if r["rank"] is None else 1.0 / r["rank"] for r in per_query]
    ndcgs = [r["ndcg_at_10"] for r in per_query]
    lats = [r["latency_ms"] for r in per_query]
    return {
        "n": n,
        "recall_at_1": hits1 / n,
        "recall_at_5": hits5 / n,
        "recall_at_10": hits10 / n,
        "mrr": statistics.mean(rrs),
        "ndcg_at_10": statistics.mean(ndcgs),
        "p50_latency_ms": percentile(lats, 0.50),
        "p95_latency_ms": percentile(lats, 0.95),
    }


def evaluate(name, binary, home, model, mode, queries, extra_args=None):
    per_query = []
    misses = []
    errors = 0
    for q in queries:
        grades, gold = query_grades(q)
        order, dt, err = search(binary, home, model, mode, q["query"], extra_args)
        if err:
            errors += 1
        rank = gold_rank(order, gold)
        ndcg = ndcg_at_k(order, grades, 10)
        if rank is None:
            misses.append(q["query"])
        per_query.append({
            "query": q["query"],
            "category": q.get("category", "all"),
            "rank": rank,
            "ndcg_at_10": ndcg,
            "latency_ms": dt * 1000.0,
            "top_5": order[:5],
        })

    agg = aggregate_metrics(per_query)
    by_cat_rows = defaultdict(list)
    for row in per_query:
        by_cat_rows[row["category"]].append(row)
    by_category = {cat: aggregate_metrics(rows) for cat, rows in sorted(by_cat_rows.items())}

    return {
        "target": name,
        "binary": binary,
        "model": model or "(default)",
        "mode": mode,
        "rerank_host": os.environ.get("RECALL_RERANK_HOST", ""),
        "rerank_model": os.environ.get("RECALL_RERANK_MODEL", ""),
        "extra_args": extra_args or [],
        "errors": errors,
        **agg,
        "by_category": by_category,
        "misses": misses,
        "per_query": per_query,
    }


def parse_target(spec):
    """Parse NAME=HOME[:MODEL[:BIN]]."""
    if "=" not in spec:
        raise ValueError(f"bad --target {spec!r}: expected NAME=HOME[:MODEL[:BIN]]")
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    # Careful: model names like qwen3-embedding:0.6b contain a colon!
    # Support '|' as an unambiguous separator: NAME=HOME|MODEL|BIN
    if "|" in rest:
        p = rest.split("|")
        home = p[0]
        model = p[1] if len(p) > 1 else ""
        binary = p[2] if len(p) > 2 and p[2] else "recall"
        return name, binary, home, model
    home = parts[0]
    model = ":".join(parts[1:]) if len(parts) > 1 else ""
    return name, "recall", home, model


def print_table(results):
    print(f"\n{'target':<14}{'mode':<10}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'MRR':>8}{'nDCG10':>8}{'p50ms':>8}{'p95ms':>8}")
    print("-" * 77)
    for r in results:
        print(
            f"{r['target']:<14}{r['mode']:<10}"
            f"{r['recall_at_1']:>7.3f}{r['recall_at_5']:>7.3f}{r['recall_at_10']:>7.3f}"
            f"{r['mrr']:>8.3f}{r['ndcg_at_10']:>8.3f}"
            f"{r['p50_latency_ms']:>8.0f}{r['p95_latency_ms']:>8.0f}"
        )
    # Category breakdown if more than one category exists
    for r in results:
        cats = r.get("by_category", {})
        if len(cats) > 1:
            print(f"\n  [{r['target']}/{r['mode']}] by category:")
            for cat, m in cats.items():
                print(
                    f"    {cat:<16} n={m['n']:<3} R@1={m['recall_at_1']:.3f} "
                    f"R@5={m['recall_at_5']:.3f} MRR={m['mrr']:.3f} nDCG@10={m['ndcg_at_10']:.3f}"
                )


def print_compare(results, baseline_path):
    base_list = json.load(open(baseline_path))
    base_by_mode = {r["mode"]: r for r in base_list}
    print(f"\n=== Delta vs {baseline_path} ===")
    for r in results:
        b = base_by_mode.get(r["mode"])
        if not b:
            continue
        dr1 = r["recall_at_1"] - b["recall_at_1"]
        dr5 = r["recall_at_5"] - b["recall_at_5"]
        dmrr = r["mrr"] - b["mrr"]
        dndcg = r["ndcg_at_10"] - b["ndcg_at_10"]
        dlat = r["p50_latency_ms"] - b["p50_latency_ms"]
        print(
            f"  {r['target']}/{r['mode']}: "
            f"R@1 {dr1:+.3f}  R@5 {dr5:+.3f}  MRR {dmrr:+.3f}  nDCG@10 {dndcg:+.3f}  p50 {dlat:+.0f}ms"
        )
        # Per-query wins vs regressions
        b_q = {x["query"]: x["rank"] for x in b.get("per_query", [])}
        wins, regs = [], []
        for x in r.get("per_query", []):
            old = b_q.get(x["query"])
            new = x["rank"]
            old_v = 999 if old is None else old
            new_v = 999 if new is None else new
            if new_v < old_v:
                wins.append((old, new, x["query"]))
            elif new_v > old_v:
                regs.append((old, new, x["query"]))
        print(f"    wins={len(wins)} regressions={len(regs)}")
        for old, new, q in regs[:5]:
            print(f"      REG  {old}->{new}: {q[:70]}")
        for old, new, q in wins[:5]:
            print(f"      WIN  {old}->{new}: {q[:70]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default="eval/fixture.json")
    ap.add_argument("--target", action="append", default=[],
                    help="NAME=HOME|MODEL|BIN (repeatable; MODEL and BIN optional)")
    ap.add_argument("--bge-home", help="legacy: bge-m3 $HOME")
    ap.add_argument("--qwen-home", help="legacy: qwen3-embedding:0.6b $HOME")
    ap.add_argument("--modes", nargs="+", default=["semantic", "hybrid"])
    ap.add_argument("--extra-arg", action="append", default=[],
                    help="extra flag passed to recall (repeatable)")
    ap.add_argument("--compare", help="baseline JSON file to diff against")
    ap.add_argument("--allow-errors", action="store_true",
                    help="exit 0 even when queries fail or hit fallback warnings")
    ap.add_argument("--out", default="eval/runs/latest.json")
    args = ap.parse_args()

    fx = json.load(open(args.fixture))
    queries = fx["queries"]

    backends = []
    for spec in args.target:
        backends.append(parse_target(spec))
    if args.bge_home:
        backends.append(("bge-m3", "recall", args.bge_home, "bge-m3"))
    if args.qwen_home:
        backends.append(("qwen3-0.6b", "recall", args.qwen_home, "qwen3-embedding:0.6b"))
    if not backends:
        ap.error("provide at least one --target or --bge-home/--qwen-home")

    results = []
    for mode in args.modes:
        for name, binary, home, model in backends:
            print(f"running {name} / {mode} over {len(queries)} queries…", file=sys.stderr)
            results.append(evaluate(name, binary, home, model, mode, queries, args.extra_arg))

    print_table(results)
    if args.compare:
        print_compare(results, args.compare)

    print()
    for r in results:
        if r["misses"]:
            print(
                f"{r['target']}/{r['mode']} missed ({len(r['misses'])}/{r['n']} not in top {LIMIT}): "
                + "; ".join(m[:45] for m in r["misses"][:8])
            )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}")
    total_errors = sum(r["errors"] for r in results)
    if total_errors > 0 and not args.allow_errors:
        print(f"eval failed: {total_errors} query errors/fallbacks recorded", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
