"""KnowledgeService: the only way any caller (API, MCP tools, agent) reaches document content.

Every method takes a Principal whose team came from the API key. Visibility is enforced here
and inside the indexes, never in a prompt. Restricted and missing items produce the same
NotFoundError with the same message.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from qdrant_client import QdrantClient

from app.config import Settings
from app.ingest.chunker import Chunk, chunk_documents
from app.ingest.loader import Document, load_documents
from app.retrieval.models import Embedder, Reranker
from app.retrieval.retriever import Hit, HybridRetriever
from app.retrieval.store import DenseIndex, ScopedBM25
from app.security.acl import NOT_FOUND_MESSAGE, allowed_teams
from app.security.auth import Principal

log = logging.getLogger(__name__)


class NotFoundError(Exception):
    """Raised for anything the caller cannot see. Same message whether it is restricted or missing."""

    def __init__(self) -> None:
        super().__init__(NOT_FOUND_MESSAGE)


@dataclass(frozen=True)
class Section:
    doc_id: str
    title: str
    version: str
    date: str
    section_id: str
    section: str
    text: str


@dataclass(frozen=True)
class Source:
    doc_id: str
    title: str
    team: str
    version: str
    date: str
    sections: list[dict] = field(default_factory=list)


class KnowledgeService:
    def __init__(self, documents: list[Document], chunks: list[Chunk], retriever: HybridRetriever, superseded: list[Document]):
        self.documents = {d.doc_id: d for d in documents}
        self.superseded = superseded
        self.retriever = retriever
        self._sections: dict[tuple[str, str], list[Chunk]] = {}
        for c in chunks:
            self._sections.setdefault((c.doc_id, c.section_id), []).append(c)

    # ---- construction -------------------------------------------------
    @classmethod
    def build(cls, settings: Settings, client: QdrantClient | None = None, strategy: str | None = None,
              reranker_model: str | None = None) -> "KnowledgeService":
        strategy = strategy or settings.chunk_strategy
        loaded = load_documents(settings.docs_dir)
        chunks = chunk_documents(loaded.documents, strategy)
        embedder = Embedder(settings.embedding_model, settings.fastembed_cache_path, settings.onnx_threads)
        reranker = (
            Reranker(reranker_model or settings.reranker_model, settings.fastembed_cache_path,
                     settings.onnx_threads, settings.rerank_batch_size)
            if settings.use_reranker else None
        )
        if client is None:
            client = QdrantClient(url=settings.qdrant_url) if settings.qdrant_url else QdrantClient(location=":memory:")
        dense = DenseIndex(client, settings.qdrant_collection, embedder)
        dense.build(chunks, strategy, loaded.content_hash)
        retriever = HybridRetriever(
            chunks={c.chunk_id: c for c in chunks},
            dense=dense,
            bm25=ScopedBM25(chunks),
            embedder=embedder,
            reranker=reranker,
            candidates=settings.candidates_per_retriever,
            rrf_k=settings.rrf_k,
            rerank_candidates=settings.rerank_candidates,
        )
        log.info(
            "knowledge base ready: %d documents, %d chunks (%s), %d superseded skipped",
            len(loaded.documents), len(chunks), strategy, len(loaded.superseded),
        )
        return cls(loaded.documents, chunks, retriever, loaded.superseded)

    # ---- public API (all access-controlled) ----------------------------
    def search(self, principal: Principal, query: str, top_k: int = 5, **kwargs) -> list[Hit]:
        teams = allowed_teams(principal.team)
        hits = self.retriever.search(query, principal.team, top_k=top_k, **kwargs)
        safe = [h for h in hits if h.chunk.team in teams]
        if len(safe) != len(hits):  # should be impossible; the indexes already filter
            log.error("security: dropped %d out-of-scope hits for team %s", len(hits) - len(safe), principal.team)
        return safe

    def get_section(self, principal: Principal, doc_id: str, section_id: str) -> Section:
        # One lookup and one check on every path, so restricted and missing take the same time and raise the same error.
        parts = self._sections.get((str(doc_id).strip(), str(section_id).strip()))
        visible = parts is not None and parts[0].team in allowed_teams(principal.team)
        if not visible:
            raise NotFoundError()
        first = parts[0]
        text = "\n\n".join(p.text for p in sorted(parts, key=lambda p: p.part))
        return Section(first.doc_id, first.title, first.version, first.date, first.section_id, first.section, text)

    def list_sources(self, principal: Principal) -> list[Source]:
        teams = allowed_teams(principal.team)
        out = []
        for doc in sorted(self.documents.values(), key=lambda d: d.title):
            if doc.team not in teams:
                continue
            secs = [
                {"section_id": sid, "section": parts[0].section}
                for (did, sid), parts in self._sections.items()
                if did == doc.doc_id
            ]
            out.append(Source(doc.doc_id, doc.title, doc.team, doc.version, doc.date, secs))
        return out
