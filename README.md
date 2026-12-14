# Document Q&A Assistant with Citations (RAG)

![CI](https://github.com/KuroloffS/rag-doc-assistant/actions/workflows/ci.yml/badge.svg)

Ask questions about a document collection and get short answers with numbered citations
you can open. Retrieval combines vector search and BM25 keyword search, then a
cross-encoder reranks the passages. An evaluation harness measures what each step adds.

<!-- Live demo: add the Streamlit URL here after deploying, as **Live demo:** <url> -->

**Stack:** Python, LangChain, Qdrant, FastEmbed (BGE embeddings + cross-encoder reranker), BM25, Streamlit, Langfuse, pytest, Docker, GitHub Actions

## Results

_In progress:_ retrieval scores (Hit@5, MRR) for vector, hybrid and hybrid + reranker search, and answer quality from an LLM judge, will be added here.

<!--
Run `make eval` (retrieval) and `make eval-answers` (answers, needs an LLM) on **your** document set,
then paste `eval/results/results.md` here.

| Retrieval mode | Hit@5 | MRR |
| --- | --- | --- |
| Vector only | _…_ | _…_ |
| Hybrid (vector + BM25) | _…_ | _…_ |
| Hybrid + reranker | _…_ | _…_ |

| Answers (hybrid + reranker) | Value |
| --- | --- |
| Faithfulness (LLM judge) | _…_ |
| Correctness vs reference | _…_ |
| Refusal accuracy on unanswerable questions | _…_ |
| p50 / p95 latency | _…_ |
| Average cost per answer | _…_ |
-->

## Architecture

```mermaid
flowchart LR
    D[PDF / Markdown / HTML] --> L[loaders.py<br/>sections + metadata]
    L --> C[chunking.py<br/>800-char chunks + titles]
    C --> E[FastEmbed<br/>bge-small embeddings]
    E --> Q[(Qdrant)]
    C --> B[BM25 index]
    U[Question] --> V[vector search] & K[keyword search]
    Q --> V
    B --> K
    V & K --> F[Reciprocal Rank Fusion]
    F --> R[cross-encoder reranker]
    R --> P[LangChain prompt -> LLM]
    P --> A["Answer with numbered citations"]
    P -.-> T[Langfuse traces]
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env        # add an LLM key (Gemini free tier, Groq, or local Ollama)
make ingest                 # chunks + embeds data/docs (first run downloads ~100 MB of models)
make app                    # http://localhost:8501
make eval                   # retrieval metrics for the three modes
make test                   # offline tests, no keys or downloads needed
```

Without an LLM key the app still runs in **offline mode**: it shows the best-matching
sentences with citations instead of a generated answer.

## Use your own documents

1. Delete the sample files in `data/docs/` (they describe a fictional bank) and add your own PDFs, Markdown, HTML or text files. Check the license and credit it below.
2. Write about 40 questions in `eval/questions.jsonl`. For each one, copy a short **exact phrase** from the document that contains the answer into `evidence`. Add a few questions the documents can't answer, with `"reference_answer": null`.
3. `make ingest`, then `make eval` and `make eval-answers` to score retrieval and answers.

## Deploy free on Streamlit Community Cloud

1. Push the repo to GitHub (public).
2. share.streamlit.io → New app → pick the repo, main file `app/streamlit_app.py`.
3. Advanced settings → Secrets: add `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (TOML format, for example `LLM_MODEL = "..."`).
4. Answers are cached for 24 hours, so repeated questions cost nothing and survive free-tier rate limits.

With Docker instead: `make up` starts a Qdrant server and the app.

## Project structure

```
src/rag/
  loaders.py     read PDF / Markdown / HTML / text into sections with source, page, title
  chunking.py    overlapping chunks with stable ids and a "contextual header" (section title)
  embeddings.py  FastEmbed model, or an offline hashing embedder for tests
  index.py       Qdrant collection + BM25 index, saved to index/ and reloaded at start-up
  retrieve.py    vector / hybrid (RRF) / hybrid + cross-encoder reranking
  generate.py    LangChain prompt + chat model, citation parsing, offline fallback
  pipeline.py    retrieve -> generate -> citations, timings, tokens, cost
  tracing.py     optional Langfuse callbacks
  cli.py         `python -m rag.cli ingest | ask`
app/streamlit_app.py   chat UI
eval/run_eval.py       retrieval metrics + LLM-as-judge answer grading
tests/                 25 offline tests, including a headless run of the Streamlit app
```

## How it works

Read in this order: `loaders.py` → `chunking.py` → `index.py` → `retrieve.py` → `generate.py` → `pipeline.py` → `eval/run_eval.py`.

1. **Loading with metadata.** Every section remembers its file, page and heading, so answers can cite exactly where they came from.
2. **Chunking.** Text is cut into about 800-character pieces with 120 characters of overlap, so a sentence cut at a border still appears whole in one chunk. The section title is added to the text that gets embedded ("contextual chunk header"); this helps short chunks match questions.
3. **Embeddings.** `bge-small-en-v1.5` turns text into 384 numbers; similar meanings end up close together. BGE expects a different prefix for queries and passages, which `query_embed` / `passage_embed` handle.
4. **Hybrid search.** Vector search understands meaning ("international transfer" ≈ "wire abroad") but can miss exact terms such as product codes or amounts. BM25 catches exact words. Reciprocal Rank Fusion merges both lists using ranks only, because their scores are on different scales.
5. **Reranking.** A cross-encoder reads the question and each candidate passage together and scores relevance. It is too slow to run on every chunk, so it reranks only the top 20 fused candidates.
6. **Grounded generation.** The prompt allows only the numbered passages, requires a citation after each sentence, and requires a fixed refusal sentence when the answer isn't there. Citation numbers are parsed and mapped back to sources.
7. **Evaluation.** Retrieval is scored without any LLM: is the passage containing the evidence phrase in the top 5 (hit@5), and how high (MRR)? Answers are graded by an LLM judge for faithfulness and correctness. Check the judge against your own labels on 10 answers before trusting it.
8. **Production touches.** Answer caching, an offline mode, Langfuse tracing, CI that runs a retrieval gate, and a nightly workflow that runs the full evaluation.

## Limitations and next steps

- Add a FastAPI backend (like the one in [fraud-detection-api](https://github.com/KuroloffS/fraud-detection-api)) so other services can call it.
- Add query rewriting for follow-up questions in a conversation.
- Use a larger embedding model or fine-tune embeddings on your domain if hit@5 is low.
- Filter retrieval by metadata (document type, date) and add per-user access control.

## Data

The sample documents in `data/docs/` describe a fictional bank and were written for this project. If you replace them, credit the source and license of your documents here.

## More projects

[Real-time Fraud Detection API](https://github.com/KuroloffS/fraud-detection-api) · [AI Data-Analyst Agent (LangGraph + MCP)](https://github.com/KuroloffS/data-analyst-agent) · [Fine-tuned LLM for Ticket Extraction (QLoRA)](https://github.com/KuroloffS/ticket-extraction-llm) · [Visual Defect Detection on CPU (ONNX INT8)](https://github.com/KuroloffS/defect-detection-onnx)
