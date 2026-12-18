PY ?= .venv/bin/python

.PHONY: install index index-offline run test eval eval-offline

install:            ## create venv and install dependencies
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

index:              ## build FAISS + hypergraph from data/corpus with Ollama embeddings
	$(PY) scripts/build_index.py --backend ollama

index-offline:      ## same, with offline TF-IDF embeddings
	$(PY) scripts/build_index.py --backend tfidf

run:                ## start the web app on http://localhost:8000
	$(PY) -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

test:
	EMBEDDING_BACKEND=tfidf $(PY) -m pytest -q tests

eval:               ## thesis results with Ollama (embeddings + LLM answers)
	$(PY) evaluation/run_comparison.py --backend ollama --rebuild --ablation --with-llm --name ollama_bge-m3

eval-offline:       ## retrieval-only results, no Ollama needed
	$(PY) evaluation/run_comparison.py --backend tfidf --rebuild --ablation --name tfidf_offline
