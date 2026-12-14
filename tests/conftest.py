"""Tests run fully offline: hashing embeddings, lexical reranker, fake LLMs."""

from __future__ import annotations

import dataclasses

import pytest

from rag.config import ROOT, Settings
from rag.index import DocumentIndex
from rag.retrieve import HybridRetriever, make_reranker


def offline_settings(index_dir) -> Settings:
    return dataclasses.replace(
        Settings.from_env(),
        docs_dir=ROOT / "data" / "docs",
        index_dir=index_dir,
        embeddings_backend="hashing",
        reranker_backend="lexical",
        qdrant_url="",
        llm_base_url="",
        llm_api_key="",
        llm_model="",
    )


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    return offline_settings(tmp_path_factory.mktemp("index"))


@pytest.fixture(scope="session")
def index(settings) -> DocumentIndex:
    return DocumentIndex.build(settings)


@pytest.fixture(scope="session")
def retriever(index, settings) -> HybridRetriever:
    return HybridRetriever(index, make_reranker(settings))
