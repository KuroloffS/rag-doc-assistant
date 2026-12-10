# Shortcuts. On Windows without `make`, copy the command after the target name.
export PYTHONPATH := src

.PHONY: help install ingest ask app eval eval-answers test lint format up

help:          ## list commands
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /\t/'

install:       ## install dependencies
	pip install -r requirements-dev.txt

ingest:        ## build the index from data/docs (downloads the embedding model the first time)
	python -m rag.cli ingest

ask:           ## make ask Q="How much is the overdraft fee?"
	python -m rag.cli ask "$(Q)"

app:           ## chat UI at http://localhost:8501
	streamlit run app/streamlit_app.py

eval:          ## retrieval metrics for the 3 modes -> eval/results/results.md
	python eval/run_eval.py

eval-answers:  ## + answer quality with an LLM judge (needs LLM_* settings)
	python eval/run_eval.py --generation

test:          ## offline tests (no downloads, no API keys)
	pytest -q

lint:
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check --fix .

up:            ## Qdrant server + app with docker compose
	docker compose up --build
