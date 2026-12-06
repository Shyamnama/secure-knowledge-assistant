"""Storage for chunks: Qdrant (dense vectors) plus one BM25 index per access scope.

Access filtering happens here, inside the search itself:
- Qdrant queries carry a `team IN allowed` payload filter, so restricted vectors are never scored.
- Each BM25 index is built only from the chunks one scope may see, so term statistics
  (IDF) carry no information about restricted documents.
"""

from __future__ import annotations

import logging
import re
import uuid

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from app.ingest.chunker import Chunk
from app.retrieval.models import Embedder
from app.security.acl import VISIBILITY, allowed_teams, scope_name

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_STOP = frozenset(
    "a an the of to in on for and or is are be by with at as it this that from how what when who "
    "which do does i my me can must should will much many long".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class DenseIndex:
    def __init__(self, client: QdrantClient, base_name: str, embedder: Embedder):
        self.client = client
        self.base_name = base_name
        self.embedder = embedder
        self.collection = ""

    def build(self, chunks: list[Chunk], strategy: str, content_hash: str) -> None:
        """Create (or reuse) the collection for this exact corpus version, then drop stale ones."""
        prefix = f"{self.base_name}_{strategy}_"
        name = prefix + content_hash
        existing = {c.name for c in self.client.get_collections().collections}
        if name in existing and self.client.count(name).count == len(chunks):
            log.info("reusing Qdrant collection %s (%d chunks)", name, len(chunks))
        else:
            if name in existing:
                self.client.delete_collection(name)
            self.client.create_collection(
                name,
                vectors_config=models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE),
            )
            self.client.create_payload_index(name, "team", field_schema=models.PayloadSchemaType.KEYWORD)
            vectors = self.embedder.embed_passages([c.embed_text for c in chunks])
            self.client.upsert(
                name,
                points=[
                    models.PointStruct(id=point_id(c.chunk_id), vector=v, payload=c.payload())
                    for c, v in zip(chunks, vectors)
                ],
                wait=True,
            )
            log.info("indexed %d chunks into Qdrant collection %s", len(chunks), name)
        for old in existing:
            if old != name and old.startswith(prefix):
                self.client.delete_collection(old)
                log.info("dropped stale collection %s", old)
        self.collection = name

    def search(self, query_vector: list[float], teams: frozenset[str], limit: int) -> list[tuple[str, float]]:
        if not teams:
            return []
        res = self.client.query_points(
            self.collection,
            query=query_vector,
            query_filter=models.Filter(
                must=[models.FieldCondition(key="team", match=models.MatchAny(any=sorted(teams)))]
            ),
            limit=limit,
            with_payload=["chunk_id", "team"],
        )
        return [(p.payload["chunk_id"], float(p.score)) for p in res.points]


class ScopedBM25:
    """One BM25 index per caller scope, each built only from that scope's visible chunks."""

    def __init__(self, chunks: list[Chunk]):
        self._indexes: dict[str, tuple[BM25Okapi, list[str]]] = {}
        for caller_team in VISIBILITY:
            visible = [c for c in chunks if c.team in allowed_teams(caller_team)]
            if not visible:
                continue
            corpus = [tokenize(c.embed_text) for c in visible]
            self._indexes[scope_name(caller_team)] = (BM25Okapi(corpus), [c.chunk_id for c in visible])

    def search(self, query: str, caller_team: str, limit: int) -> list[tuple[str, float]]:
        entry = self._indexes.get(scope_name(caller_team))
        tokens = tokenize(query)
        if entry is None or not tokens:
            return []
        bm25, ids = entry
        scores = bm25.get_scores(tokens)
        ranked = sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)
        return [(cid, float(s)) for cid, s in ranked[:limit] if s > 0]
