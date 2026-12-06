"""Lazy, process-wide fastembed models (ONNX on CPU)."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder


def _cache_dir(explicit: str | None) -> str | None:
    return explicit or os.environ.get("FASTEMBED_CACHE_PATH")


@lru_cache(maxsize=4)
def get_embedder(model_name: str, cache_dir: str | None = None, threads: int | None = None) -> TextEmbedding:
    return TextEmbedding(model_name, cache_dir=_cache_dir(cache_dir), threads=threads)


@lru_cache(maxsize=4)
def get_reranker(model_name: str, cache_dir: str | None = None, threads: int | None = None) -> TextCrossEncoder:
    return TextCrossEncoder(model_name, cache_dir=_cache_dir(cache_dir), threads=threads)


class Embedder:
    def __init__(self, model_name: str, cache_dir: str | None = None, threads: int | None = None):
        self.model = get_embedder(model_name, cache_dir, threads)
        self.dim = int(len(next(iter(self.model.embed(["dimension probe"])))))

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [np.asarray(v, dtype=np.float32).tolist() for v in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # query_embed adds the model's retrieval instruction (BGE uses one for queries).
        return np.asarray(next(iter(self.model.query_embed(text))), dtype=np.float32).tolist()


class Reranker:
    def __init__(self, model_name: str, cache_dir: str | None = None, threads: int | None = None, batch_size: int = 4):
        self.model_name = model_name
        self.model = get_reranker(model_name, cache_dir, threads)
        self.batch_size = batch_size

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        return [float(s) for s in self.model.rerank(query, documents, batch_size=self.batch_size)]
