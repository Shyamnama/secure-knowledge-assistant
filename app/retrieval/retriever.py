"""Hybrid retrieval: dense (Qdrant) + BM25, fused with reciprocal rank fusion, then cross-encoder rerank."""

from __future__ import annotations

from dataclasses import dataclass

from app.ingest.chunker import Chunk
from app.retrieval.models import Embedder, Reranker
from app.retrieval.store import DenseIndex, ScopedBM25
from app.security.acl import allowed_teams


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float            # reranker score if reranking is on, else the RRF score
    rrf_score: float
    dense_rank: int | None
    bm25_rank: int | None


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    def __init__(
        self,
        chunks: dict[str, Chunk],
        dense: DenseIndex,
        bm25: ScopedBM25,
        embedder: Embedder,
        reranker: Reranker | None,
        candidates: int = 20,
        rrf_k: int = 60,
        rerank_candidates: int = 12,
    ):
        self.chunks = chunks
        self.dense = dense
        self.bm25 = bm25
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.rerank_candidates = rerank_candidates

    def search(
        self,
        query: str,
        caller_team: str,
        top_k: int = 5,
        mode: str = "hybrid",       # "dense" | "bm25" | "hybrid"  (ablation switch)
        rerank: bool = True,
    ) -> list[Hit]:
        teams = allowed_teams(caller_team)
        if not teams or not query.strip():
            return []

        dense_ids: list[str] = []
        bm25_ids: list[str] = []
        if mode in ("dense", "hybrid"):
            dense_ids = [cid for cid, _ in self.dense.search(self.embedder.embed_query(query), teams, self.candidates)]
        if mode in ("bm25", "hybrid"):
            bm25_ids = [cid for cid, _ in self.bm25.search(query, caller_team, self.candidates)]

        fused = rrf([r for r in (dense_ids, bm25_ids) if r], self.rrf_k)
        ordered = sorted(fused, key=fused.get, reverse=True)[: self.candidates]
        # Defense in depth: never let a chunk outside the caller's scope through, even if an index misbehaves.
        candidates = [self.chunks[cid] for cid in ordered if cid in self.chunks and self.chunks[cid].team in teams]

        if rerank and self.reranker is not None and candidates:
            candidates = candidates[: self.rerank_candidates]
            scores = self.reranker.score(query, [c.embed_text for c in candidates])
        else:
            scores = [fused[c.chunk_id] for c in candidates]

        d_rank = {cid: i for i, cid in enumerate(dense_ids, start=1)}
        b_rank = {cid: i for i, cid in enumerate(bm25_ids, start=1)}
        hits = [
            Hit(chunk=c, score=s, rrf_score=fused[c.chunk_id], dense_rank=d_rank.get(c.chunk_id), bm25_rank=b_rank.get(c.chunk_id))
            for c, s in zip(candidates, scores)
        ]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
