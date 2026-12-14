"""Three retrieval modes, so the evaluation can show what each step adds:

* vector        - embedding similarity only
* hybrid        - vector + BM25 keyword search, merged with Reciprocal Rank Fusion (RRF)
* hybrid_rerank - hybrid candidates re-scored by a cross-encoder, which reads the
                  question and passage together (slower, usually more precise)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from rag.chunking import Chunk
from rag.config import Settings
from rag.index import DocumentIndex, tokenize

MODES = ("vector", "hybrid", "hybrid_rerank")


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge ranked lists of ids: score(id) = sum over lists of 1 / (k + rank).

    RRF needs no score normalisation, which matters because BM25 scores and cosine
    similarities live on completely different scales.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class LexicalReranker:
    """Offline stand-in for a cross-encoder: share of query words found in the passage."""

    name = "lexical"

    def score(self, query: str, texts: list[str]) -> list[float]:
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return [0.0] * len(texts)
        return [len(query_tokens & set(tokenize(text))) / len(query_tokens) for text in texts]


class FastEmbedReranker:
    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model_name
        self._model = TextCrossEncoder(model_name=model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, texts)]


def make_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker_backend == "none":
        return None
    if settings.reranker_backend == "lexical":
        return LexicalReranker()
    if settings.reranker_backend == "fastembed":
        return FastEmbedReranker(settings.reranker_model)
    raise ValueError(f"Unknown RERANKER_BACKEND {settings.reranker_backend!r}")


class HybridRetriever:
    def __init__(self, index: DocumentIndex, reranker: Reranker | None = None, candidates: int = 20):
        self.index = index
        self.reranker = reranker
        self.candidates = candidates

    def retrieve(self, query: str, mode: str = "hybrid_rerank", k: int = 5) -> list[RetrievedChunk]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

        if mode == "vector":
            hits = self.index.vector_search(query, k)
            return [RetrievedChunk(chunk, score, rank) for rank, (chunk, score) in enumerate(hits, 1)]

        vector_ids = [chunk.id for chunk, _ in self.index.vector_search(query, self.candidates)]
        keyword_ids = [chunk.id for chunk, _ in self.index.keyword_search(query, self.candidates)]
        fused = reciprocal_rank_fusion([vector_ids, keyword_ids])

        if mode == "hybrid_rerank" and self.reranker is not None:
            pool = [self.index.by_id[chunk_id] for chunk_id, _ in fused[: self.candidates]]
            scores = self.reranker.score(query, [chunk.search_text for chunk in pool])
            # sorted() is stable, so equal rerank scores keep their RRF order
            ranked = sorted(zip(pool, scores, strict=True), key=lambda pair: pair[1], reverse=True)
            return [RetrievedChunk(chunk, score, rank) for rank, (chunk, score) in enumerate(ranked[:k], 1)]

        return [
            RetrievedChunk(self.index.by_id[chunk_id], score, rank)
            for rank, (chunk_id, score) in enumerate(fused[:k], 1)
        ]
