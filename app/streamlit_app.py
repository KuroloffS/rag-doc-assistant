"""Chat UI for the document assistant.

Run locally:  streamlit run app/streamlit_app.py
On Streamlit Community Cloud, put LLM_BASE_URL / LLM_API_KEY / LLM_MODEL in the app's Secrets.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402


def copy_secrets_to_env() -> None:
    """Streamlit Cloud keeps settings in st.secrets; our code reads environment variables."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, str):
                os.environ.setdefault(key, value)
    except Exception:  # no secrets file locally
        pass


copy_secrets_to_env()

from rag.config import Settings  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.retrieve import MODES  # noqa: E402

MODE_LABELS = {
    "vector": "Vector only",
    "hybrid": "Hybrid (vector + BM25)",
    "hybrid_rerank": "Hybrid + reranker",
}

st.set_page_config(page_title="Document Q&A", layout="wide")


@st.cache_resource(show_spinner="Loading models and the index...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline.from_settings(Settings.from_env())


@st.cache_data(show_spinner=False, ttl=24 * 3600, max_entries=500)
def cached_answer(question: str, mode: str, k: int) -> dict:
    """Cache answers so repeated questions cost no API calls (and survive quota limits)."""
    return get_pipeline().answer(question, mode=mode, k=k).to_dict()


def sample_questions(n: int = 4) -> list[str]:
    path = ROOT / "eval" / "questions.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [row["question"] for row in rows if row.get("evidence")][:n]


def render(result: dict) -> None:
    with st.chat_message("user"):
        st.write(result["question"])
    with st.chat_message("assistant"):
        st.markdown(result["text"])
        tokens = result["usage"].get("total_tokens")
        details = [result["llm"], MODE_LABELS[result["mode"]], f"{result['timings_ms']['total']:.0f} ms"]
        if tokens:
            details.append(f"{tokens} tokens")
        st.caption(" · ".join(details))
        for citation in result["citations"]:
            label = f"[{citation['number']}] {citation['source']}"
            if citation["page"]:
                label += f", page {citation['page']}"
            with st.expander(label):
                if citation["title"]:
                    st.caption(citation["title"])
                st.write(citation["text"])


pipeline = get_pipeline()
index = pipeline.retriever.index

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Retrieval", MODES, index=2, format_func=MODE_LABELS.get)
    k = st.slider("Passages per answer", min_value=3, max_value=10, value=5)
    st.divider()
    st.caption(f"LLM: {pipeline.llm_name}")
    st.caption(f"Index: {len(index.chunks)} chunks from {len({c.source for c in index.chunks})} documents")
    st.caption(f"Embeddings: {index.embedder.name}")

st.title("Document Q&A with citations")
st.write("Answers come only from the indexed documents, with numbered citations you can open.")

if "history" not in st.session_state:
    st.session_state.history = []

samples = sample_questions()
if samples:
    columns = st.columns(len(samples))
    for i, (column, sample) in enumerate(zip(columns, samples, strict=True)):
        if column.button(sample, key=f"sample-{i}", width="stretch"):
            st.session_state.pending = sample

question = st.chat_input("Ask a question about the documents") or st.session_state.pop("pending", None)
if question:
    with st.spinner("Searching and answering..."):
        st.session_state.history.append(cached_answer(question, mode, k))

for result in st.session_state.history[-10:]:
    render(result)
