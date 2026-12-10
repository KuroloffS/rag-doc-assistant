import pytest

from rag.index import DocumentIndex, tokenize
from rag.retrieve import MODES, reciprocal_rank_fusion


def test_rrf_rewards_items_ranked_well_in_both_lists():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]]))
    assert fused["a"] == fused["b"] > fused["c"] == fused["d"]


def test_tokenize_drops_stopwords_and_keeps_amounts():
    assert tokenize("What is the fee of $25.00?") == ["fee", "$25.00"]


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_returns_k_passages(retriever, mode):
    results = retriever.retrieve("overdraft fee", mode=mode, k=3)
    assert len(results) == 3
    assert [r.rank for r in results] == [1, 2, 3]


@pytest.mark.parametrize(
    ("question", "evidence"),
    [
        ("What is the fee for sending an international wire?", "International outgoing wires cost $40"),
        ("What credit score is required to get a personal loan?", "minimum credit score of 640"),
        ("How long are records kept after I close my account?", "seven years after the account is closed"),
    ],
)
def test_hybrid_rerank_finds_the_evidence(retriever, question, evidence):
    texts = [r.chunk.text for r in retriever.retrieve(question, mode="hybrid_rerank", k=5)]
    assert any(evidence in text for text in texts)


def test_index_reloads_from_disk(index, settings):
    reloaded = DocumentIndex.load(settings, index.embedder)
    assert [c.id for c in reloaded.chunks] == [c.id for c in index.chunks]
    query = "replacement card delivery"
    assert reloaded.vector_search(query, 3)[0][0].id == index.vector_search(query, 3)[0][0].id


def test_loading_with_another_embedder_is_refused(index, settings):
    from rag.embeddings import HashingEmbedder

    with pytest.raises(ValueError, match="Rebuild"):
        DocumentIndex.load(settings, HashingEmbedder(dim=64))
