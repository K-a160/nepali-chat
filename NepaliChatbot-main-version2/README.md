# HyperNepaliRAG
### Hyper Knowledge Graph for Nepali-Specific Chatbot Response Generation

A Nepali chatbot that answers questions from documents. It compares two ways of finding the right passages:

- **Chunk RAG (baseline):** split documents into passages, embed them, and return the most similar ones.
- **HyperNepaliRAG (proposed):** build a *hypergraph* in which every passage is a hyperedge connecting all the entities it mentions (places, people, mountains, festivals …). Retrieval starts from passages that match the question, then follows shared entities to related passages (multi-hop).

The project includes the web app, a Nepali document corpus, a 96-question evaluation set with gold evidence, and a script that produces the results tables for the thesis.

> Final-year thesis project — Ashish Dotel

---

## Contents

1. [Research question](#1-research-question)
2. [How it works](#2-how-it-works)
3. [Project structure](#3-project-structure)
4. [Setup](#4-setup)
5. [Running the app](#5-running-the-app)
6. [Evaluation (results chapter)](#6-evaluation-results-chapter)
7. [Results so far](#7-results-so-far)
8. [API](#8-api)
9. [Configuration](#9-configuration)
10. [Tests](#10-tests)
11. [Limitations and next steps](#11-limitations-and-next-steps)
12. [Author](#12-author)

---

## 1. Research question

> Does organising Nepali documents as an entity hypergraph retrieve better evidence for a chatbot than conventional chunk-based RAG, especially for questions that need facts from more than one passage?

Example of a multi-hop question:

> **विश्वको सबैभन्दा अग्लो हिमाल पर्ने जिल्ला कुन प्रदेशमा पर्छ?**
> *(In which province is the district that contains the world's highest mountain?)*

The answer needs two facts from two documents: सगरमाथा → **सोलुखुम्बु** (mountains document), then सोलुखुम्बु → **कोशी प्रदेश** (provinces document). The question never names सोलुखुम्बु, so similarity search alone often misses the second passage. The hypergraph reaches it through the shared entity.

## 2. How it works

```
             ┌──────────── indexing (scripts/build_index.py) ───────────┐
 .md/.txt/.pdf → sentence-aware chunks ──► embeddings ──► FAISS index    (chunk RAG)
                        │                       │
                        └─► entity extraction ──┴──► hypergraph          (HyperNepaliRAG)
                            (gazetteer / LLM)        node = entity, hyperedge = passage

             ┌──────────── question time ────────────────────────────────┐
 question ─► embed ─┬─► chunk:      FAISS top-k
                    ├─► hypergraph: seeds = dense ⊕ entity match (IDF-weighted, RRF)
                    │               + multi-hop expansion through shared entities
                    └─► hybrid:     reciprocal-rank fusion of both
                              │
                              ▼
            numbered passages + question ─► Ollama LLM ─► answer with [n] citations + sources
```

**Entity extraction** ([entity_extractor.py](backend/services/entity_extractor.py)). A gazetteer of 314 Nepali entities with about 150 aliases ([nepali_entities.json](data/gazetteer/nepali_entities.json)) is matched with Nepali-aware word boundaries. Case markers attached to nouns are accepted (काठमाडौं**मा**, पोखरा**को**), but a name is not matched inside a longer word (भोजपुर is not found inside भोजपुरी). The longest match wins (कोशी प्रदेश, not the river कोशी). English aliases map to the same node, so *Mount Everest* reaches सगरमाथा. A pattern rule adds unknown names such as "<X> ताल" or "<X> नदी". There is an optional LLM extractor (`ENTITY_EXTRACTOR=llm|hybrid`), and its results are cached on disk.

**Hypergraph retrieval** ([hypergraph_service.py](backend/services/hypergraph_service.py)) works in three steps:

1. **Seeds.** Two rankings are fused: dense similarity and entity overlap. Entity overlap is weighted by IDF. Hub entities found in more than 20% of passages (e.g. नेपाल) are ignored like stopwords.
2. **Expansion.** From the seeds, the search follows shared entities to neighbouring passages. It prefers *bridge* entities that the question did not name, and scales each neighbour by its similarity to the question.
3. **Budget.** With k slots, expansion gets at most `min(2, k//2)` and the seeds get the rest. Every mode returns exactly k passages, so the comparison is fair.

**Embeddings** ([embeddings.py](backend/services/embeddings.py)):
- `ollama`: the default; use the multilingual `bge-m3`.
- `tfidf`: character n-grams with no model and no network, for tests, offline runs and a lexical baseline.

The index records which backend built it and refuses to mix them.

## 3. Project structure

```
NepaliChatbot-main-version2/
├── backend/
│   ├── main.py                    FastAPI app, serves the UI
│   ├── config.py                  all settings (read from .env)
│   ├── llm.py                     Ollama chat / translation / vision calls
│   ├── rag.py                     entry point used by the chat: retrieve + format context
│   ├── memory.py                  conversation history
│   ├── services/
│   │   ├── entity_extractor.py    Nepali entity extraction (gazetteer, patterns, LLM)
│   │   ├── embeddings.py          ollama / tfidf embeddings
│   │   ├── rag_service.py         ingestion, sentence chunking, FAISS, delete/rebuild
│   │   ├── hypergraph_service.py  hypergraph build + seed/expand retrieval
│   │   ├── hybrid_retrieval.py    chunk | hypergraph | hybrid (+ ablations), fixed k
│   │   └── chat_service.py        one chat turn: history → retrieval → LLM → sources
│   ├── routes/                    chat, sessions, documents (RAG), translate, auth
│   ├── models/schemas.py          request/response models
│   ├── database/                  SQLAlchemy models + repository (SQLite)
│   ├── auth/                      JWT helpers
│   └── utils/logger.py
├── frontend/                      index.html, style.css, app.js (no build step)
├── data/
│   ├── corpus/                    8 Nepali documents (geography, provinces, mountains/rivers/lakes,
│   │                              history, constitution, culture, heritage, population/economy)
│   ├── gazetteer/                 nepali_entities.json — entity list + aliases
│   ├── documents/                 (generated) files currently indexed
│   ├── vector_store/              (generated) FAISS index, metadata, embedding info
│   └── hypergraph/                (generated) hypergraph.json + edge vectors
├── evaluation/
│   ├── datasets/nepali_qa.json    96 questions with answers, aliases and gold evidence
│   ├── metrics.py                 recall, full support, MRR, nDCG, answer-in-context, F1, bootstrap
│   ├── run_comparison.py          produces the results tables
│   ├── results/tfidf_offline/     results from the offline run (see §7)
│   └── evaluator.py, run_eval.py  end-to-end latency test against the running server
├── scripts/build_index.py         build FAISS + hypergraph from a folder
├── tests/                         pytest suite (runs offline)
├── deployment/                    Dockerfile, docker-compose (Ollama + app + Nginx), nginx.conf
├── Makefile                       shortcuts: install, index, run, test, eval
├── requirements.txt
└── .env.example
```

## 4. Setup

Requirements: Python 3.10+ and [Ollama](https://ollama.com) for the chat model. Ollama is not needed for the offline evaluation or the tests.

```bash
cd NepaliChatbot-main-version2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# models (once)
ollama pull gemma3:12b     # chat model; any Ollama chat model works
ollama pull bge-m3         # multilingual embedding model

# build the knowledge base from data/corpus
python scripts/build_index.py              # uses EMBEDDING_BACKEND from .env
python scripts/build_index.py --backend tfidf   # offline alternative
```

Running `make install` and then `make index` does the same.

## 5. Running the app

```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
# open http://localhost:8000   (API docs: http://localhost:8000/docs)
```

The UI has three tabs:

- **💬 Chat** answers in the selected language. Each answer shows a **📚 sources** panel with the passages it used. Passages found through the graph are marked **↪ multi-hop**, along with the entities they were reached *via*.
- **🔬 Compare** runs Chunk, Hyper and Hybrid retrieval side by side on one question, without the LLM. Passages that only one method found are highlighted. This tab is useful for the thesis demo.
- **🌐 Translate** translates text and documents (OCR needs a vision model in Ollama).

The sidebar holds the knowledge base:
- upload PDF/TXT/MD files
- remove documents (their passages leave the index and the graph)
- turn RAG on or off
- choose the retrieval mode
- see graph statistics

On phones the sidebar opens from the ☰ button.

Docker: `docker compose -f deployment/docker-compose.yml up -d`. The file header lists the model-pull commands.

## 6. Evaluation (results chapter)

```bash
# offline: retrieval metrics only, about 10 s, no Ollama
python evaluation/run_comparison.py --backend tfidf --rebuild --ablation --name tfidf_offline

# final thesis numbers: real embeddings + LLM answers for every mode and for "LLM only"
python evaluation/run_comparison.py --backend ollama --model bge-m3 --rebuild --ablation --with-llm --name ollama_bge-m3
```

The results go to `evaluation/results/<name>/`:
- `results.md`: ready-to-paste tables
- `summary.json`
- `per_question.jsonl`: what each mode retrieved
- `results.csv`

**Dataset** ([nepali_qa.json](evaluation/datasets/nepali_qa.json)) has 96 questions:

| Type | Count | What it tests |
|---|---|---|
| Single-hop (Nepali) | 59 | The answer is in one passage |
| Multi-hop (Nepali) | 25 | 2–3 passages linked by a bridge entity the question does not name |
| English questions | 12 (3 multi-hop) | Cross-lingual: English question, Nepali documents |

Each question has an answer, aliases and the exact evidence sentence(s) from the corpus. The script checks that every evidence sentence exists before it runs.

**Metrics** ([metrics.py](evaluation/metrics.py)):

| Metric | Meaning |
|---|---|
| Recall@k | Share of the gold evidence retrieved |
| Full support@k | All evidence retrieved; the key multi-hop metric |
| Hit@k, MRR, nDCG | Standard ranking metrics |
| Answer in context | The gold answer appears in the retrieved text (needs no LLM) |
| Accuracy, token F1 | With `--with-llm` |
| Paired bootstrap | 95% confidence intervals for the difference from the chunk baseline |

**Ablations** show which component matters:
- `hypergraph_noexp`: no multi-hop expansion
- `hypergraph_noent`: no entity seeding

## 7. Results so far

These results use the **offline TF-IDF embeddings**, with k = 5 and 96 questions. Full tables are in [evaluation/results/tfidf_offline/results.md](evaluation/results/tfidf_offline/results.md).

| Mode | Full support@5 (all) | Multi-hop (ne) | English Qs | Answer in context@5 |
|---|---|---|---|---|
| Chunk RAG (baseline) | 0.760 | 0.560 | 0.000 | 0.792 |
| **HyperNepaliRAG** | **0.875** | **0.680** | **0.667** | **0.885** |
| Hybrid (RRF) | 0.823 | 0.600 | 0.417 | 0.844 |
| − multi-hop expansion | 0.823 | 0.520 | 0.583 | 0.833 |
| − entity seeding | 0.802 | 0.680 | 0.083 | 0.833 |

- HyperNepaliRAG beats chunk RAG on full support by **+0.115**, with a 95% CI of [+0.042, +0.198] (paired bootstrap).
- The ablation separates the two components:
  - **Multi-hop expansion** drives the multi-hop gain: 0.52 → 0.68 when expansion is added.
  - **Entity seeding with English aliases** drives the cross-lingual gain: 0.08 → 0.67.
- On single-hop questions all modes reach 1.0, so the hypergraph costs nothing there.
- The multi-hop difference alone (+0.12 on 25 questions) is **not yet statistically significant**. More multi-hop questions would settle it.

The numbers for the thesis should come from the Ollama run (`bge-m3` + chat model). Report both runs. The offline run is a useful lexical baseline.

## 8. API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/chat` | `{message, session_id?, language?, retrieval_mode?}` → reply, `sources[]`, `retrieval_mode` |
| GET | `/api/sessions/` · `/api/sessions/{id}` | Conversation history |
| DELETE | `/api/sessions/{id}` | Delete a conversation |
| POST | `/api/documents/upload` | Upload and index a PDF/TXT/MD file |
| GET | `/api/documents/status` | Documents, retrieval mode, embedding model, graph statistics |
| DELETE | `/api/documents/{filename}` | Remove a document from the index and the graph |
| POST | `/api/documents/rag/toggle?enabled=` | Turn RAG on or off |
| GET/PUT | `/api/documents/retrieval` | Read or set the server's retrieval mode |
| POST | `/api/documents/retrieve` | Retrieval only: `{query, mode, k}` → passages and question entities |
| GET | `/api/documents/graph` | Hypergraph statistics |
| POST | `/api/documents/reindex` | Rebuild everything from `data/documents` |
| POST | `/api/translate/text`, `/api/translate/document` | Translation |
| POST | `/api/auth/register`, `/api/auth/login`, GET `/api/auth/me` | JWT auth |

Interactive docs are at `/docs`.

## 9. Configuration

All settings are in [.env.example](.env.example). The most important ones:

| Variable | Default | Notes |
|---|---|---|
| `OLLAMA_MODEL` | `gemma3:12b` | Chat model |
| `EMBEDDING_BACKEND` | `ollama` | `ollama` or `tfidf` |
| `RAG_EMBEDDING_MODEL` | `bge-m3` | Must be multilingual for Nepali |
| `RETRIEVAL_MODE` | `hybrid` | `chunk`, `hypergraph` or `hybrid`. Hybrid is the safer default for uploaded documents whose names are not in the gazetteer. On the evaluation corpus, `hypergraph` scored best. |
| `RAG_TOP_K` | `5` | Passages given to the LLM |
| `HYPERGRAPH_EXPAND_LIMIT` / `_HOPS` | `2` / `1` | Expansion budget |
| `HYPERGRAPH_HUB_RATIO` | `0.2` | Entities in more than this share of passages are ignored |
| `ENTITY_EXTRACTOR` | `gazetteer` | `gazetteer`, `llm` or `hybrid` |

After you change `EMBEDDING_BACKEND` or the embedding model, rebuild with `python scripts/build_index.py`.

## 10. Tests

```bash
EMBEDDING_BACKEND=tfidf python -m pytest -q tests     # or: make test
```

The 18 tests cover:
- entity matching, including suffixes, boundaries, aliases and the pattern rule
- chunking
- that every mode returns exactly k passages
- multi-hop expansion reaching the bridge passage
- that deleting a document removes its passages
- the metrics
- dataset validity
- an API smoke test with the LLM mocked

## 11. Limitations and next steps

- **Corpus and dataset.** Both were written for this project from general knowledge. *Check the facts against official sources* (census reports, the constitution text) before submission, and add real documents (government PDFs, textbooks) for a larger test.
- **No held-out split.** The hub-entity rule was added after looking at results on the same 96 questions. For the thesis, either write about 30 extra questions as a test set, or report this openly.
- **Gazetteer coverage.** Entity seeding only helps for names in the gazetteer. For new documents, add names to `data/gazetteer/nepali_entities.json` or use `ENTITY_EXTRACTOR=hybrid`. The LLM extractor is implemented but has not been evaluated yet; that would be a good extra experiment.
- **Answer-level results** need the Ollama run (`--with-llm`). Possible extras: an LLM-as-judge score and a small human evaluation.
- **Concurrency.** The SQLite database and the in-process index assume a single worker.

## 12. Author

| | |
|---|---|
| **Student** | Ashish Dotel |
| **Thesis** | HyperNepaliRAG: Hyper Knowledge Graph for Nepali-Specific Chatbot Response Generation |
| **Stack** | FastAPI · Ollama · FAISS · SQLite · HTML/CSS/JS |
