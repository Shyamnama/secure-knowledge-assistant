"""Part G: chunk size experiment on the Employee Handbook questions (Q15-35).

Compares "chapter" chunks (whole `##` chapters, ~450 words) with "subsection" chunks (`###`, ~100 words):
- retrieval: chapter hit@5 and subsection hit@5 (free, no LLM)
- answers (--with-agent, costs tokens): answer facts correct, and whether the citation points at the
  exact subsection the answer key names.

Usage:  python -m eval.chunking_experiment [--with-agent]
"""

from __future__ import annotations

import argparse

from qdrant_client import QdrantClient

from app.config import get_settings
from app.retrieval.service import KnowledgeService
from eval.common import facts_ok, load_cases, principal_for, save_json


def chapter_of(section_id: str) -> str:
    """'5-3-working-from-another-location' -> '5'"""
    return section_id.split("-", 1)[0]


def expected_chapters(case) -> set[str]:
    return {chapter_of(i.split("#", 1)[1]) for g in case["citations"] for i in g if i.startswith("all-employee-handbook#")}


def expected_sections(case) -> set[str]:
    return {i for g in case["citations"] for i in g}


def retrieval_metrics(svc: KnowledgeService, cases: list[dict], strategy: str) -> list[dict]:
    rows = []
    for c in cases:
        hits = svc.search(principal_for(c["key"]), c["question"], top_k=5)
        ids = [f"{h.chunk.doc_id}#{h.chunk.section_id}" for h in hits]
        hb_chapters = {chapter_of(h.chunk.section_id) for h in hits if h.chunk.doc_id == "all-employee-handbook"}
        other_doc_hit = any(i in expected_sections(c) and not i.startswith("all-employee-handbook#") for i in ids)
        rows.append({
            "id": c["id"],
            "chapter_hit@5": bool(hb_chapters & expected_chapters(c)) or other_doc_hit,
            "subsection_hit@5": bool(set(ids) & expected_sections(c)) if strategy == "subsection" else None,
            "top": ids,
            "avg_chunk_words": round(sum(len(h.chunk.text.split()) for h in hits) / max(len(hits), 1)),
        })
    return rows


def agent_metrics(svc: KnowledgeService, cases: list[dict], strategy: str) -> tuple[list[dict], dict]:
    from app.agent.graph import Agent
    from app.agent.llm import ClaudeLLM

    s = get_settings()
    llm = ClaudeLLM(s.anthropic_model, s.llm_max_tokens)
    agent = Agent(svc, llm, s)
    rows = []
    for c in cases:
        res = agent.ask(principal_for(c["key"]), c["question"])
        ok, _ = facts_ok(res.answer, c["facts"], c.get("forbid"))
        cited = {f"{x['doc_id']}#{x['section_id']}" for x in res.citations}
        exact = all(cited & set(g) for g in c["citations"])
        rows.append({"id": c["id"], "facts_ok": ok, "exact_subsection_cited": exact, "cited": sorted(cited),
                     "answer": res.answer})
    return rows, llm.usage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-agent", action="store_true")
    args = ap.parse_args()
    s = get_settings()
    cases = [c for c in load_cases()["answerable"] if 15 <= c["id"] <= 35]
    client = QdrantClient(location=":memory:")
    out = {}
    for strategy in ("chapter", "subsection"):
        svc = KnowledgeService.build(s, client=client, strategy=strategy)
        r = retrieval_metrics(svc, cases, strategy)
        res = {
            "chapter_hit@5": sum(x["chapter_hit@5"] for x in r) / len(r),
            "subsection_hit@5": (sum(x["subsection_hit@5"] for x in r) / len(r)) if strategy == "subsection" else None,
            "avg_chunk_words": round(sum(x["avg_chunk_words"] for x in r) / len(r)),
            "retrieval_rows": r,
        }
        if args.with_agent:
            rows, usage = agent_metrics(svc, cases, strategy)
            res["answer_facts_ok"] = sum(x["facts_ok"] for x in rows) / len(rows)
            res["exact_subsection_cited"] = sum(x["exact_subsection_cited"] for x in rows) / len(rows)
            res["agent_rows"] = rows
            res["llm_usage"] = usage
        out[strategy] = res
        print(strategy, {k: v for k, v in res.items() if not k.endswith("rows")})
    path = save_json("chunking.json", out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
