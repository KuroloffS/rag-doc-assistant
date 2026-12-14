from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag.generate import REFUSAL, is_refusal, parse_citations
from rag.pipeline import RAGPipeline


def test_parse_citations_keeps_order_and_drops_invalid_numbers():
    assert parse_citations("A [2]. B [1][2]. C [9].", n_passages=3) == [2, 1]


def test_is_refusal():
    assert is_refusal(REFUSAL)
    assert not is_refusal("The fee is $6 [1].")


def test_llm_answer_with_citations(retriever, settings):
    llm = FakeListChatModel(responses=["The overdraft fee is $25 per item [1]."])
    pipeline = RAGPipeline(retriever, llm=llm, settings=settings)
    answer = pipeline.answer("How much is the overdraft fee?", mode="hybrid_rerank", k=4)
    assert answer.text.startswith("The overdraft fee is $25")
    assert [c.number for c in answer.citations] == [1]
    assert answer.citations[0].text == answer.contexts[0].chunk.text
    assert not answer.refused
    assert answer.timings_ms["total"] >= answer.timings_ms["retrieve"]


def test_llm_refusal_is_detected(retriever, settings):
    pipeline = RAGPipeline(retriever, llm=FakeListChatModel(responses=[REFUSAL]), settings=settings)
    answer = pipeline.answer("Can I trade cryptocurrency?", k=3)
    assert answer.refused
    assert answer.citations == []


def test_offline_mode_returns_cited_sentences(retriever, settings):
    pipeline = RAGPipeline(retriever, llm=None, settings=settings)
    answer = pipeline.answer("How much is the monthly maintenance fee for Everyday Checking?", k=3)
    assert "Offline mode" in answer.text
    assert "$6" in answer.text
    assert answer.citations
    assert answer.llm == "offline (extractive)"
