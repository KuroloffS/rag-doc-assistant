"""Answer generation: a LangChain prompt -> chat model chain, plus an offline fallback.

Any OpenAI-compatible endpoint works (Gemini, Groq, OpenRouter, a local Ollama...):
set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL. With nothing set, the app runs in
offline mode and shows the best-matching sentences instead of a generated answer.
"""

from __future__ import annotations

import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from rag.config import Settings
from rag.index import tokenize
from rag.retrieve import RetrievedChunk

REFUSAL = "I could not find this in the documents."

SYSTEM_PROMPT = """You answer questions about a document collection.
Rules:
- Use ONLY the numbered context passages. Never use outside knowledge.
- After each sentence, cite the passages it uses, like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: "I could not find this in the documents."
- Be concise: one to four sentences. Keep numbers, amounts and dates exactly as written."""

HUMAN_PROMPT = "Context passages:\n\n{context}\n\nQuestion: {question}"

CITATION = re.compile(r"\[(\d+)\]")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def format_context(retrieved: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{number}] ({item.chunk.citation_label})\n{item.chunk.text}"
        for number, item in enumerate(retrieved, start=1)
    )


def build_chain(llm: BaseChatModel) -> Runnable:
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])
    return prompt | llm


def parse_citations(text: str, n_passages: int) -> list[int]:
    """Passage numbers cited in the answer, in order of first appearance, ignoring bad numbers."""
    seen: list[int] = []
    for match in CITATION.finditer(text):
        number = int(match.group(1))
        if 1 <= number <= n_passages and number not in seen:
            seen.append(number)
    return seen


def is_refusal(text: str) -> bool:
    return "could not find this in the documents" in text.lower()


def message_text(message: BaseMessage) -> str:
    return message.text if isinstance(message.text, str) else str(message.content)


def make_llm(settings: Settings) -> BaseChatModel | None:
    if not settings.llm_configured:
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url or None,
        api_key=settings.llm_api_key or "not-needed",  # local servers such as Ollama ignore the key
        temperature=0,
        max_retries=2,
        timeout=60,
    )


def extractive_answer(question: str, retrieved: list[RetrievedChunk], max_sentences: int = 2) -> str:
    """Offline mode: the passage sentences sharing the most words with the question."""
    if not retrieved:
        return REFUSAL
    query = set(tokenize(question))
    scored = []
    for number, item in enumerate(retrieved, start=1):
        for sentence in SENTENCE_END.split(item.chunk.text.replace("\n", " ")):
            words = set(tokenize(sentence))
            if words:
                overlap = len(query & words) / max(len(query), 1)
                scored.append((overlap, -number, sentence.strip(), number))
    scored.sort(reverse=True)
    best = scored[:max_sentences]
    body = " ".join(f"{sentence} [{number}]" for _, _, sentence, number in best)
    return f"(Offline mode: no LLM configured. Most relevant sentences:) {body}"
