"""
qdrant_init.py

Embeds Sahih Al-Bukhari hadith chunks with fastembed
(BAAI/bge-small-en-v1.5) and upserts them into a Qdrant collection.

The script is idempotent:
  - The collection is only created if it does not already exist.
  - Points are uploaded with upsert semantics (insert-or-overwrite),
    so re-running the script will not create duplicates.

Required env variables (in .env):
    API_KEY          – Qdrant cloud API key
    CLUSTER_ENDPOINT – Qdrant cloud cluster URL
                       e.g. https://xxxxxxxx.us-east.aws.cloud.qdrant.io

Optional env variable:
    COLLECTION_NAME  – defaults to "sahih_bukhari"

Each Qdrant point stores:
  • vector  – 384-dim BAAI/bge-small-en-v1.5 embedding of chunk_text
  • id      – the integer `id` field from the chunked JSON (stable, unique)
  • payload – all other metadata fields:
                original_id, chunk_id, reference, narrator, chunk_text
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    PointStruct,
    VectorParams,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHUNKED_JSON = Path(__file__).parent / "json" / "en_Sahih_Al-Bukhari_chunked-80-20.json"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
VECTOR_DIM = 384  # bge-small-en-v1.5 output dimension
BATCH_SIZE = 256  # points per upsert call
embedder = TextEmbedding(
    model_name=EMBED_MODEL,
)


def build_client() -> QdrantClient:
    """Create and return a QdrantClient from env variables."""
    api_key = os.environ.get("API_KEY")
    endpoint = os.environ.get("CLUSTER_ENDPOINT")

    if not api_key:
        print("[ERROR] API_KEY environment variable not found.", file=sys.stderr)
        sys.exit(1)
    if not endpoint:
        print(
            "[ERROR] CLUSTER_ENDPOINT environment variable not found.", file=sys.stderr
        )
        sys.exit(1)

    print(f"[INFO]  Connecting to Qdrant at {endpoint}")
    return QdrantClient(api_key=api_key, url=endpoint)


def ensure_collection_exists(client: QdrantClient, collection_name: str) -> None:
    """Create the collection only if it does not already exist (idempotent)."""
    existing = {c.name for c in client.get_collections().collections}
    if collection_name in existing:
        print(
            f"[INFO]  Collection '{collection_name}' already exists, skipping creation."
        )
    else:
        print(f"[INFO]  Creating collection '{collection_name}' …")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        print(f"[INFO]  Collection '{collection_name}' created.")


def load_chunks(path: Path) -> list[dict]:
    """Load the chunked hadith JSON."""
    print(f"[INFO]  Loading chunks from {path}")
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    print(f"[INFO]  Loaded {len(data):,} chunks.")
    return data


def embed_and_upsert(
    client: QdrantClient,
    collection_name: str,
    chunks: list[dict],
) -> None:
    """
    Embed every chunk_text with fastembed and upsert into Qdrant.

    Stored per point
    ----------------
    id      : integer id from the JSON (unique, stable)
    vector  : 384-dim embedding of chunk_text
    payload : {original_id, chunk_id, reference, narrator, chunk_text}
    """
    print(f"[INFO]  Loading embedding model '{EMBED_MODEL}' …")

    texts = [c["chunk_text"] for c in chunks]

    print(f"[INFO]  Embedding {len(texts):,} chunks (this may take a while) …")
    # fastembed returns a generator; materialise to index alongside chunks
    vectors = list(embedder.embed(texts))
    print(f"[INFO]  Embedding complete.")

    total = len(chunks)
    upserted = 0

    for batch_start in range(0, total, BATCH_SIZE):
        batch_chunks = chunks[batch_start : batch_start + BATCH_SIZE]
        batch_vectors = vectors[batch_start : batch_start + BATCH_SIZE]

        points = [
            PointStruct(
                id=chunk["id"],  # stable integer id
                vector=vector.tolist(),
                payload={
                    "original_id": chunk["original_id"],
                    "chunk_id": chunk["chunk_id"],
                    "reference": chunk["reference"],
                    "narrator": chunk["narrator"],
                    "chunk_text": chunk["chunk_text"],
                    "complete_english_text": chunk["complete_english_text"],
                },
            )
            for chunk, vector in zip(batch_chunks, batch_vectors)
        ]

        client.upsert(collection_name=collection_name, points=points)
        upserted += len(points)
        print(f"[INFO]  Upserted {upserted:,}/{total:,} points …", end="\r")

    print()  # newline after \r progress line
    print(f"[INFO]  Done. {upserted:,} points upserted into '{collection_name}'.")


def main() -> None:
    load_dotenv("./.env")

    collection_name = os.environ.get("QDRANT_COLLECTION_NAME", "sahih_bukhari")

    client = build_client()
    ensure_collection_exists(client, collection_name)
    chunks = load_chunks(CHUNKED_JSON)
    embed_and_upsert(client, collection_name, chunks)


if __name__ == "__main__":
    main()
