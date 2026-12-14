import importlib.util
import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag.config import ROOT
from rag.generate import REFUSAL
from rag.pipeline import RAGPipeline

spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
run_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)


def test_first_hit_rank():
    assert run_eval.first_hit_rank(["no", "Fee  is $6", "x"], "fee is $6") == 2
    assert run_eval.first_hit_rank(["no"], "fee") is None


def test_retrieval_eval_on_sample_docs(retriever, settings):
    pipeline = RAGPipeline(retriever, llm=None, settings=settings)
    questions = run_eval.load_questions(ROOT / "eval" / "questions.jsonl")
    results = run_eval.retrieval_eval(pipeline, questions, ["vector", "hybrid", "hybrid_rerank"], k=5)
    assert results["hybrid_rerank"]["questions"] == 12
    # Offline hashing embeddings are weak; real embeddings score higher. This is a smoke floor.
    assert results["hybrid_rerank"]["hit_rate"] >= 0.75, results


def test_generation_eval_with_fake_llm_and_judge(retriever, settings):
    questions = [
        {
            "id": "a",
            "question": "How much is the overdraft fee?",
            "reference_answer": "$25",
            "evidence": "$25",
        },
        {"id": "b", "question": "Can I trade crypto?", "reference_answer": None, "evidence": None},
    ]
    answering_llm = FakeListChatModel(responses=["It is $25 per item [1].", REFUSAL])
    judge = FakeListChatModel(responses=[json.dumps({"faithful": 1, "correct": 1, "reason": "ok"})])
    pipeline = RAGPipeline(retriever, llm=answering_llm, settings=settings)
    report = run_eval.generation_eval(pipeline, questions, "hybrid_rerank", 3, judge)
    assert report["faithfulness"] == 1.0
    assert report["correctness"] == 1.0
    assert report["refusal_accuracy"] == 1.0
    markdown = run_eval.to_markdown({"hybrid": {"hit_rate": 1, "mrr": 1, "p50_ms": 1}}, report, 3)
    assert "faithfulness" in markdown


def test_parse_judgement_handles_extra_text():
    assert run_eval.parse_judgement('Sure! {"faithful": 1, "correct": 0, "reason": "x"}')["correct"] == 0
    assert run_eval.parse_judgement("not json")["faithful"] == 0
