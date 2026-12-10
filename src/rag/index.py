"""The searchable index: chunks + vectors in Qdrant + a BM25 keyword index.

Files written to INDEX_DIR:
  chunks.jsonl   one chunk per line (text + source metadata)
  vectors.npy    one embedding per chunk, same order
  meta.json      embedding model, dimension, settings used

Without QDRANT_URL the vectors are loaded into an in-memory Qdrant at start-up (fine for
thousands of chunks, ideal for free hosting). With QDRANT_URL they live in a Qdrant server.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from rag.chunking import Chunk, chunk_sections
from rag.config import Settings
from rag.embeddings import Embedder, make_embedder
from rag.loaders import load_documents

TOKEN = re.compile(r"[a-z0-9$%.]+")
STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it my of on or the to was what "
    "when where which who why will with you your me we our this that there".split()
)


def tokenize(text: str) -> list[str]:
    tokens = (t.strip(".") for t in TOKEN.findall(text.lower()))
    return [t for t in tokens if t and t not in STOPWORDS]


class DocumentIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        embedder: Embedder,
        client: QdrantClient,
        collection: str,
    ):
        self.chunks = chunks
        self.by_id = {chunk.id: chunk for chunk in chunks}
        self.embedder = embedder
        self.client = client
        self.collection = collection
        self._bm25 = BM25Okapi([tokenize(chunk.search_text) for chunk in chunks])
        self.vectors = vectors

    # ---------- building and loading ----------
    @classmethod
    def build(cls, settings: Settings, embedder: Embedder | None = None) -> DocumentIndex:
        embedder = embedder or make_embedder(settings)
        sections = load_documents(settings.docs_dir)
        chunks = chunk_sections(sections, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            raise ValueError(f"No supported documents found in {settings.docs_dir}")
        vectors = embedder.embed_documents([chunk.search_text for chunk in chunks])

        index_dir = Path(settings.index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk.to_dict()) + "\n")
        np.save(index_dir / "vectors.npy", vectors)
        meta = {
            "embedding_model": embedder.name,
            "dim": int(embedder.dim),
            "chunks": len(chunks),
            "documents": len({c.source for c in chunks}),
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "built_at": datetime.now(timezone.utc).isoformat(),
        }
        (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))

        client = _client(settings)
        _upload(client, settings.collection, chunks, vectors, recreate=True)
        return cls(chunks, vectors, embedder, client, settings.collection)

    @classmethod
    def load(cls, settings: Settings, embedder: Embedder | None = None) -> DocumentIndex:
        index_dir = Path(settings.index_dir)
        meta = json.loads((index_dir / "meta.json").read_text())
        embedder = embedder or make_embedder(settings)
        if meta["embedding_model"] != embedder.name:
            raise ValueError(
                f"Index was built with {meta['embedding_model']} but the embedder is {embedder.name}. "
                "Rebuild it with `python -m rag.cli ingest`."
            )
        chunks = [Chunk(**json.loads(line)) for line in (index_dir / "chunks.jsonl").read_text().splitlines()]
        vectors = np.load(index_dir / "vectors.npy")
        client = _client(settings)
        needs_upload = not settings.qdrant_url or not _collection_has(
            client, settings.collection, len(chunks)
        )
        if needs_upload:
            _upload(client, settings.collection, chunks, vectors, recreate=True)
        return cls(chunks, vectors, embedder, client, settings.collection)

    @classmethod
    def load_or_build(cls, settings: Settings, embedder: Embedder | None = None) -> DocumentIndex:
        if (Path(settings.index_dir) / "meta.json").exists():
            try:
                return cls.load(settings, embedder)
            except ValueError:
                pass  # built with another embedding model: rebuild below
        return cls.build(settings, embedder)

    # ---------- searching ----------
    def vector_search(self, query: str, limit: int) -> list[tuple[Chunk, float]]:
        query_vector = self.embedder.embed_query(query)
        points = self.client.query_points(
            collection_name=self.collection, query=query_vector.tolist(), limit=limit, with_payload=False
        ).points
        return [(self.by_id[str(point.id)], float(point.score)) for point in points]

    def keyword_search(self, query: str, limit: int) -> list[tuple[Chunk, float]]:
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:limit]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


def _client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    return QdrantClient(":memory:")


def _collection_has(client: QdrantClient, collection: str, expected: int) -> bool:
    if not client.collection_exists(collection):
        return False
    return client.count(collection_name=collection).count == expected


def _upload(
    client: QdrantClient, collection: str, chunks: list[Chunk], vectors: np.ndarray, recreate: bool
) -> None:
    if recreate and client.collection_exists(collection):
        client.delete_collection(collection)
    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=int(vectors.shape[1]), distance=models.Distance.COSINE),
        )
    for start in range(0, len(chunks), 256):
        batch = range(start, min(start + 256, len(chunks)))
        client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(id=chunks[i].id, vector=vectors[i].tolist(), payload=chunks[i].to_dict())
                for i in batch
            ],
        )
