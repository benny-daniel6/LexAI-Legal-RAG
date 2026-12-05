# LexAI: Agentic RAG for Legal Contracts

[![CI](https://github.com/benny-daniel6/LexAI-Legal-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/benny-daniel6/LexAI-Legal-RAG/actions/workflows/ci.yml)

**A self-hosted question-answering system for contract PDFs: FastAPI + ChromaDB retrieval with page-level citations, driven by a small ReAct agent that routes each query to vector search, a calculator, or web search, using Gemma-2-2B (Q4_K_M) served on CPU by llama.cpp.**

![LexAI user interface](docs/demo2.png)

## Highlights

| Area | What it does |
|---|---|
| Retrieval | PDF to page-aware chunks (PyMuPDF), BGE-small embeddings, ChromaDB (cosine). Answers cite source file, page and a confidence label, and the UI highlights the cited passage on the rendered page. |
| Agent | Custom ReAct loop (no framework): the LLM emits a JSON tool decision, the tool runs, the observation is fed back. Up to 2 tool iterations, then one synthesis call. A tool exception becomes an observation instead of failing the request. |
| Serving | 3 Docker Compose services: FastAPI backend, llama.cpp server (OpenAI-compatible API), ChromaDB. 10 REST endpoints plus an SSE stream of agent steps. |
| Ops | TTL + LRU query cache, structured JSON trace per query (`trace_id`, per-step latency, tool chosen), rotating log files. |
| Quality | 42 offline unit tests (52 cases with parametrization) run in GitHub Actions on every push. They need no model weights, network, or running services. |

### Measured latency

Taken from `load_test.py --concurrency 5 --requests 20` on an Intel i5 (12th gen), 16 GB RAM, CPU-only inference:

| Endpoint | P50 | P95 | Failed requests |
|---|---|---|---|
| Vector search (`POST /api/query/search`, no LLM) | 150 ms | 343 ms | 0 |
| PDF upload + chunk + embed (`POST /api/documents/upload`) | 4.1 s | 4.6 s | 0 |
| Full agent answer (`POST /api/query/`) | 56.3 s | 73.9 s | 0 |

Full-answer latency is dominated by CPU inference: each query makes 2–3 sequential LLM calls (routing, optional second routing, synthesis) on a 2B model.

## Architecture

```mermaid
graph LR
    UI[Browser SPA<br>vanilla JS] -->|REST / SSE| API[FastAPI backend]
    API --> Agent[ReAct agent]
    Agent -->|route + synthesize| LLM[llama.cpp server<br>Gemma-2-2B Q4_K_M]
    Agent --> VS[vector_search tool]
    Agent --> Calc[calculator tool<br>numexpr]
    Agent --> Web[web_scraper tool<br>DuckDuckGo]
    VS --> Chroma[(ChromaDB<br>BGE embeddings)]
    API -->|upload| PDF[PyMuPDF chunker] --> Chroma
```

Query flow:

1. **Route.** The router prompt plus any earlier observations goes to the LLM, which returns `{"tool": ..., "input": ...}`. The parser strips markdown fences, falls back to the first `{...}` block, and defaults to `vector_search` if the output is unusable.
2. **Act.** The chosen tool runs. Vector search can be scoped to one document (`doc_id`), and results below the confidence threshold are dropped.
3. **Observe.** The observation (or `[TOOL_ERROR] ...`) is appended to the history. The loop repeats until the LLM picks `none` or 2 iterations have run.
4. **Synthesize.** One final LLM call answers from all observations. Citations are de-duplicated and returned with the answer.

### Data and privacy

Documents, embeddings, the vector index and LLM inference all stay on your machine. Outbound network calls happen only when:

- the agent picks the `web_scraper` tool, which sends that search query to DuckDuckGo. The tool is always registered and there is no switch to turn it off yet;
- you set `LLM_BACKEND=gemini` (off by default; the Compose file forces `local`);
- models are downloaded for the first time from Hugging Face (the GGUF, and the embedding model on first start).

## Quickstart (Docker Compose)

Prerequisites: Docker, Python 3.11+, and several GB of free disk for the model and images.

```bash
git clone https://github.com/benny-daniel6/LexAI-Legal-RAG.git
cd LexAI-Legal-RAG

cp .env.example .env                 # compose reads this file; the defaults work as-is
pip install huggingface_hub
python download_model.py             # ~1.6 GB GGUF into ./models (mounted by llama.cpp)

docker compose up --build            # chromadb :8002, llama.cpp :8080, backend :8000
```

Open http://localhost:8000 and upload a PDF, or use http://localhost:8000/docs. To generate two sample contracts: `pip install fpdf2 && python data/create_sample_pdfs.py` (writes to `data/`).

### Running the backend outside Docker

The backend talks to ChromaDB and llama.cpp over HTTP, so those two still need to be running:

```bash
docker compose up -d chromadb llama-cpp
pip install -r requirements.txt
uvicorn backend.main:app --port 8000
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/documents/upload` | Upload a PDF, chunk it and index it |
| GET | `/api/documents/` | List indexed documents |
| DELETE | `/api/documents/{doc_id}` | Remove a document's vectors |
| GET | `/api/documents/{doc_id}/pdf` | Download the original PDF |
| GET | `/api/documents/{doc_id}/info` | Filename and page count |
| GET | `/api/documents/{doc_id}/page/{n}` | Render a page as PNG with highlighted passages |
| POST | `/api/query/` | Full agent answer with citations |
| POST | `/api/query/stream` | Same, as Server-Sent Events (one event per agent step) |
| POST | `/api/query/search` | Vector search only, no LLM |
| GET | `/api/query/health`, `/health` | Liveness and configured LLM backend |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite (`tests/`) stubs out ChromaDB and uses a scripted fake LLM, so it runs in a few seconds with no GPU, model files or network. It covers:

- **Calculator tool:** arithmetic, error handling, rejection of code-injection strings such as `__import__("os")`
- **Router parser:** plain JSON, fenced JSON, JSON embedded in prose, fallback on garbage output
- **ReAct loop:** observation passed into synthesis, iteration cap, unknown tools, tool exceptions turned into observations, step events
- **Query cache:** hits skip the LLM, `doc_id` is part of the key, TTL expiry, LRU eviction
- **PDF processing:** chunk size bounds, overlap and coverage, paragraph-boundary splitting, extraction from a generated PDF, content-hash document IDs
- **Citations:** distance-to-confidence clamping, labels, threshold filtering and de-duplication
- **API:** every query route plus document list, delete and upload validation, via FastAPI `TestClient`

CI: `.github/workflows/ci.yml` runs the suite on Python 3.11 for every push and pull request.

## Fine-tuning (pipeline only)

`fine_tuning/` contains a QLoRA training pipeline for `google/gemma-2-2b-it`: CUAD dataset preparation (`prepare_dataset.py`), training with TRL `SFTTrainer` using 4-bit NF4 quantization and LoRA r=16, alpha=32 (`train.py`), and adapter merge + GGUF export (`export_gguf.py`). **No adapter has been trained yet.** The model served today is the stock `gemma-2-2b-it` Q4_K_M GGUF.

## Configuration

Set in `.env` (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `LLM_BACKEND` | `local` | `local` (llama.cpp server) or `gemini` |
| `LLM_API_URL` | `http://localhost:8080/v1` | llama.cpp OpenAI-compatible endpoint |
| `GEMINI_API_KEY` | empty | Only used when `LLM_BACKEND=gemini` |
| `MAX_ANSWER_TOKENS` | `512` | Synthesis token limit |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers model used by ChromaDB |
| `CHROMA_HOST` / `CHROMA_PORT` | `localhost` / `8002` | ChromaDB server (Compose overrides these to `chromadb:8000`) |
| `TOP_K_RETRIEVAL` | `6` | Chunks retrieved per query |
| `CONFIDENCE_THRESHOLD` | `0.45` | Minimum confidence for a chunk to be cited |

## Project structure

```
backend/
  main.py                 FastAPI app, lifespan wiring, log rotation
  config.py               Pydantic settings from .env
  models/
    agent.py              ReAct loop, router parser, query cache, traces
    tools.py              calculator, web_scraper, vector_search
    vector_store.py       ChromaDB client wrapper
    synthesizer.py        llama.cpp / Gemini client
  routers/                documents.py, query.py
  utils/                  pdf_processor.py (chunking, page render), citation_builder.py
frontend/                 single-page UI (HTML/CSS/JS)
tests/                    offline pytest suite
fine_tuning/              QLoRA pipeline (not yet trained)
scripts/eval.py           STS + LLM-as-judge evaluation harness
load_test.py              concurrent latency benchmark
```

## Limitations and roadmap

- **Single-stage retrieval.** Retrieval is dense bi-encoder search only. A cross-encoder re-ranking stage (for example `ms-marco-MiniLM-L-6-v2`) is planned, not implemented.
- **No quality benchmark yet.** `scripts/eval.py` (embedding similarity + LLM-as-judge) exists, but no labelled question set or results are committed, so answer accuracy is not measured.
- **Slow on CPU.** Full answers take about a minute on a laptop CPU. Options: a GPU build of llama.cpp, streaming tokens, or skipping the router for obvious document questions.
- **Retries do not fire.** The `tenacity` decorators on the LLM and web-search calls wrap functions that catch their own exceptions and return an error string, so no retry is ever triggered. These functions need to re-raise.
- **The cache stores failures.** Error answers (for example when llama.cpp is down) are cached for an hour like normal answers. The cache is also per-process and in-memory.
- **Health check is shallow.** `llm_ready` is always `true`; it does not ping the llama.cpp server.
- **Web search cannot be disabled** without editing `AgenticRAG.tools`. A config flag is planned.
- **Fine-tuning not done.** The QLoRA pipeline needs a real training set. The only local dataset so far had 2 examples, and none is committed (`prepare_dataset.py` builds one from CUAD).
- **No auth or multi-tenancy.** CORS is open (`*`), and any client can upload or delete documents.

## Tech stack

FastAPI, Uvicorn, Pydantic · ChromaDB, sentence-transformers (BAAI/bge-small-en-v1.5) · llama.cpp server, Gemma-2-2B-it Q4_K_M · PyMuPDF · numexpr, duckduckgo-search · cachetools, tenacity, loguru · Docker Compose · pytest, GitHub Actions · PyTorch, PEFT, TRL (fine-tuning pipeline)
