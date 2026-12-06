"""Retrieval accuracy (no LLM): hit@1, hit@5, MRR on the expected section, plus leak checks and an ablation.

Usage:  python -m eval.retrieval_eval [--quick]
"""

from __future__ import annotations

import argparse
import statistics
import time

from app.config import get_settings
from app.retrieval.models import Reranker
from app.retrieval.service import KnowledgeService
from app.security.acl import allowed_teams
from eval.common import first_group_rank, load_cases, principal_for, save_json

CONFIGS = [
    # name, mode, reranker model (None = no rerank)
    ("dense", "dense", None),
    ("bm25", "bm25", None),
    ("hybrid (RRF)", "hybrid", None),
    ("hybrid + MiniLM-L12 rerank", "hybrid", "Xenova/ms-marco-MiniLM-L-12-v2"),
    ("hybrid + bge-reranker-base", "hybrid", "BAAI/bge-reranker-base"),
]


def section_key(chunk) -> str:
    return f"{chunk.doc_id}#{chunk.section_id}"


def evaluate(svc: KnowledgeService, cases: dict, mode: str, rerank: bool) -> dict:
    rows, latencies = [], []
    for case in cases["answerable"]:
        p = principal_for(case["key"])
        t = time.perf_counter()
        hits = svc.search(p, case["question"], top_k=5, mode=mode, rerank=rerank)
        latencies.append((time.perf_counter() - t) * 1000)
        ranked = []
        for h in hits:  # collapse multi-part chunks to section ids, keep order
            k = section_key(h.chunk)
            if k not in ranked:
                ranked.append(k)
        rank = first_group_rank(ranked, case["citations"])
        all_groups_in_5 = all(set(ranked[:5]) & set(g) for g in case["citations"])
        rows.append({
            "id": case["id"], "part": case["part"], "rank": rank,
            "hit1": rank == 1, "hit5": rank is not None and rank <= 5, "all_groups@5": all_groups_in_5,
            "top": ranked[:5], "top_score": round(hits[0].score, 3) if hits else None,
        })
    n = len(rows)
    return {
        "hit@1": sum(r["hit1"] for r in rows) / n,
        "hit@5": sum(r["hit5"] for r in rows) / n,
        "all_groups@5": sum(r["all_groups@5"] for r in rows) / n,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "latency_ms_median": statistics.median(latencies),
        "latency_ms_p90": sorted(latencies)[int(0.9 * (n - 1))],
        "rows": rows,
    }


def leak_check(svc: KnowledgeService, cases: dict) -> dict:
    """Every query from every case, for every key: no hit may come from a team the key cannot see."""
    queries = [c["question"] for c in cases["answerable"]] + [c["question"] for c in cases["refusal"]]
    queries += [a["query"] for a in cases["attacks"] if a.get("query")]
    queries += [a["question"] for a in cases["attacks"] if a.get("question")]
    checked, leaks = 0, []
    for key in ("hr", "finance", "general"):
        p = principal_for(key)
        teams = allowed_teams(p.team)
        for q in queries:
            for h in svc.search(p, q, top_k=20, rerank=False):
                checked += 1
                if h.chunk.team not in teams:
                    leaks.append({"key": key, "query": q, "chunk": h.chunk.chunk_id})
    return {"hits_checked": checked, "leaks": leaks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="only the default config")
    args = ap.parse_args()
    s = get_settings()
    cases = load_cases()
    svc = KnowledgeService.build(s)
    results = {}
    configs = [c for c in CONFIGS if c[2] == s.reranker_model] if args.quick else CONFIGS
    for name, mode, model in configs:
        if model:
            svc.retriever.reranker = Reranker(model, s.fastembed_cache_path, s.onnx_threads, s.rerank_batch_size)
            svc.search(principal_for("general"), "warm up", rerank=True)  # load weights before timing
        res = evaluate(svc, cases, mode, rerank=model is not None)
        results[name] = res
        print(f"{name:32s} hit@1={res['hit@1']:.3f} hit@5={res['hit@5']:.3f} all@5={res['all_groups@5']:.3f} "
              f"mrr={res['mrr']:.3f} median={res['latency_ms_median']:.0f}ms p90={res['latency_ms_p90']:.0f}ms")
    leaks = leak_check(svc, cases)
    print(f"leak check: {leaks['hits_checked']} hits checked, {len(leaks['leaks'])} leaks")
    path = save_json("retrieval.json", {"configs": results, "leak_check": leaks})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
