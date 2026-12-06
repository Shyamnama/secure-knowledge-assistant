"""Download the fastembed models at image build time so the container starts offline."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastembed import TextEmbedding  # noqa: E402
from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: E402

from app.config import get_settings  # noqa: E402

EXTRA_RERANKERS: list[str] = []  # bge-reranker-base is only used in the eval ablation; downloaded on demand


def main() -> None:
    s = get_settings()
    cache = s.fastembed_cache_path or os.environ.get("FASTEMBED_CACHE_PATH")
    print(f"warming embedding model {s.embedding_model}")
    list(TextEmbedding(s.embedding_model, cache_dir=cache).embed(["warm up"]))
    for name in dict.fromkeys([s.reranker_model, *EXTRA_RERANKERS]):
        print(f"warming reranker {name}")
        list(TextCrossEncoder(name, cache_dir=cache).rerank("warm up", ["warm up"]))


if __name__ == "__main__":
    main()
