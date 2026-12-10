"""Retrieve -> generate -> cite. The one class the app, CLI and evaluation all use."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from langchain_core.language_models import BaseChatModel

from rag.config import Settings
from rag.generate import (
    build_chain,
    extractive_answer,
    format_context,
    is_refusal,
    make_llm,
    message_text,
    parse_citations,
)
from rag.index import DocumentIndex
from rag.retrieve import HybridRetriever, RetrievedChunk, make_reranker
from rag.tracing import langfuse_callbacks


@dataclass
class Citation:
    number: int
    source: str
    page: int | None
    title: str | None
    text: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation]
    contexts: list[RetrievedChunk]
    mode: str
    refused: bool
    llm: str
    timings_ms: dict[str, float]
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["contexts"] = [
            {"rank": c.rank, "score": c.score, "source": c.chunk.citation_label, "text": c.chunk.text}
            for c in self.contexts
        ]
        return data


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        llm: BaseChatModel | None = None,
        settings: Settings | None = None,
        callbacks: list | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.settings = settings or Settings.from_env()
        self.callbacks = callbacks or []
        self._chain = build_chain(llm) if llm is not None else None

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        llm: BaseChatModel | None = None,
        use_configured_llm: bool = True,
    ) -> RAGPipeline:
        settings = settings or Settings.from_env()
        index = DocumentIndex.load_or_build(settings)
        retriever = HybridRetriever(index, make_reranker(settings))
        if llm is None and use_configured_llm:
            llm = make_llm(settings)
        return cls(retriever, llm, settings, langfuse_callbacks())

    @property
    def llm_name(self) -> str:
        if self.llm is None:
            return "offline (extractive)"
        return getattr(self.llm, "model_name", None) or type(self.llm).__name__

    def answer(self, question: str, mode: str = "hybrid_rerank", k: int = 5) -> Answer:
        started = time.perf_counter()
        retrieved = self.retriever.retrieve(question, mode=mode, k=k)
        retrieved_at = time.perf_counter()

        usage: dict[str, int] = {}
        if self._chain is None:
            text = extractive_answer(question, retrieved)
        else:
            message = self._chain.invoke(
                {"context": format_context(retrieved), "question": question},
                config={
                    "callbacks": self.callbacks,
                    "run_name": "rag-answer",
                    "metadata": {"mode": mode, "k": k},
                },
            )
            text = message_text(message).strip()
            usage = {
                key: int(value)
                for key, value in (getattr(message, "usage_metadata", None) or {}).items()
                if isinstance(value, int)
            }
        finished = time.perf_counter()

        citations = [
            Citation(
                n,
                retrieved[n - 1].chunk.source,
                retrieved[n - 1].chunk.page,
                retrieved[n - 1].chunk.title,
                retrieved[n - 1].chunk.text,
            )
            for n in parse_citations(text, len(retrieved))
        ]
        cost = (
            usage.get("input_tokens", 0) * self.settings.price_input_per_m
            + usage.get("output_tokens", 0) * self.settings.price_output_per_m
        ) / 1_000_000
        return Answer(
            question=question,
            text=text,
            citations=citations,
            contexts=retrieved,
            mode=mode,
            refused=is_refusal(text),
            llm=self.llm_name,
            timings_ms={
                "retrieve": round((retrieved_at - started) * 1000, 1),
                "generate": round((finished - retrieved_at) * 1000, 1),
                "total": round((finished - started) * 1000, 1),
            },
            usage=usage,
            cost_usd=round(cost, 6),
        )
