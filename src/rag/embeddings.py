"""Text embeddings.

* FastEmbedEmbedder: a real sentence-embedding model (BAAI/bge-small-en-v1.5 by default),
  run on CPU through ONNX Runtime. Downloads about 70 MB on first use.
* HashingEmbedder: no model, no download. Word and word-pair hashing. Only for tests
  and offline CI; retrieval quality is much lower.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from rag.config import Settings


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.dim = dim
        self.name = f"hashing-{dim}"
        self._vectorizer = HashingVectorizer(
            n_features=dim, alternate_sign=False, norm="l2", ngram_range=(1, 2), stop_words="english"
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._vectorizer.transform(texts).toarray().astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class FastEmbedEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name)
        self.dim = len(self.embed_query("dimension probe"))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        # passage_embed / query_embed add the prefixes some models (like BGE) were trained with
        return np.array(list(self._model.passage_embed(texts)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array(next(iter(self._model.query_embed(text))), dtype=np.float32)


def make_embedder(settings: Settings) -> Embedder:
    if settings.embeddings_backend == "hashing":
        return HashingEmbedder()
    if settings.embeddings_backend == "fastembed":
        return FastEmbedEmbedder(settings.embedding_model)
    raise ValueError(f"Unknown EMBEDDINGS_BACKEND {settings.embeddings_backend!r}")
