"""Runs the Streamlit script headlessly and asks one question (offline mode)."""

from streamlit.testing.v1 import AppTest

from rag.config import ROOT


def test_app_answers_a_question(monkeypatch, tmp_path):
    for key, value in {
        "EMBEDDINGS_BACKEND": "hashing",
        "RERANKER_BACKEND": "lexical",
        "INDEX_DIR": str(tmp_path / "index"),
        "LLM_BASE_URL": "",
        "LLM_API_KEY": "",
        "LLM_MODEL": "",
        "QDRANT_URL": "",
    }.items():
        monkeypatch.setenv(key, value)

    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    app.run()
    assert not app.exception
    app.chat_input[0].set_value("What is the fee for sending an international wire?").run()
    assert not app.exception
    rendered = " ".join(block.value for block in app.markdown)
    assert "$40" in rendered
