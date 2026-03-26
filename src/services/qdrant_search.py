"""Qdrant search service.

Exposes a single public function ``search`` used by the FastAPI routes.
"""

import os
from typing import Any

from dotenv import load_dotenv
from fastembed import TextEmbedding
from qdrant_client import QdrantClient

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 5  # default results per query

# ---------------------------------------------------------------------------
# Lazy singletons (initialised once on first call)
# ---------------------------------------------------------------------------

_embedder: TextEmbedding | None = None
_client: QdrantClient | None = None


def _get_embedder() -> TextEmbedding:
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(model_name=EMBED_MODEL)
    return _embedder


def _get_client() -> QdrantClient:
    global _client
    if _client is None:
        load_dotenv("./.env")
        api_key = os.environ.get("QDRANT_API_KEY")
        endpoint = os.environ.get("CLUSTER_ENDPOINT")
        if not api_key or not endpoint:
            raise RuntimeError(
                "QDRANT_API_KEY or CLUSTER_ENDPOINT environment variables are not set."
            )
        _client = QdrantClient(api_key=api_key, url=endpoint)
    return _client


# ---------------------------------------------------------------------------
# Public search function
# ---------------------------------------------------------------------------


def search(query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    """Embed *query* and return the *top_k* matching hadiths from Qdrant.

    Returns a list of dicts with keys:
        original_id, chunk_id, reference, narrator,
        chunk_text, complete_english_text, score
    """
    collection_name = os.environ.get("QDRANT_COLLECTION_NAME", "sahih_bukhari")

    embedder = _get_embedder()
    client = _get_client()

    query_vector = list(embedder.embed([query]))[0].tolist()

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        score_threshold=0.5,
    )

    results: list[dict[str, Any]] = []
    for hit in response.points:
        p = hit.payload or {}
        results.append(
            {
                "original_id": p.get("original_id"),
                "chunk_id": p.get("chunk_id"),
                "reference": p.get("reference"),
                "narrator": p.get("narrator"),
                "chunk_text": p.get("chunk_text"),
                "complete_english_text": p.get("complete_english_text"),
                "score": hit.score,
            }
        )

    return results
