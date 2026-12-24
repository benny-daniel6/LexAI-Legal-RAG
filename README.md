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
| Quality | 56 offline unit tests (`tests/`, incl. air-gap enforcement, 403 guard, and hybrid cache isolation) run in GitHub Actions with no GPU, weights, or network. |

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

Documents, embeddings, the vector index and LLM inference all stay on your machine. Strict offline execution is enforced by default:

- **`AIRGAP_MODE=true` / `--offline` (default):** Hard-disables `web_scraper` (omitted from both `AgenticRAG.tools` and the router prompt), blocks outbound `LLM_BACKEND=gemini` at startup, enables `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`, and returns HTTP `403` on any request attempting `allow_web_search=true`.
- **Opt-in hybrid mode (`--hybrid`, or `AIRGAP_MODE=false` + `ENABLE_WEB_SEARCH=true`):** Exposes web search strictly for non-sensitive queries. Hybrid responses are cache-isolated (`_web` key suffix) so they can never be served to an offline query.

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

### Retrieval benchmark (`scripts/eval_retrieval.py`, `scripts/results/retrieval_eval_v2.json`)

Evaluated on **`2,838` indexed legal chunks across `73` full CUAD contracts** (`125` scorable held-out queries) comparing dense-only (`BAAI/bge-small-en-v1.5`) vs. dense top-20 + cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`, T4 CUDA):

| Mode | Pipeline | Recall@5 | MRR@5 | p50 | p95 | p99 |
|---|---|---:|---:|---:|---:|---:|
| **Doc-scoped** *(matches `doc_id` UI)* | Dense-only | 57.6% | 0.3751 | 63.46 ms | 87.19 ms | 109.05 ms |
| **Doc-scoped** *(matches `doc_id` UI)* | **Dense + Reranker** | **65.6%** | **0.4876** | **120.21 ms** | **183.43 ms** | **263.26 ms** |
| Corpus-wide *(73 contracts unscoped)* | Dense-only | 7.2% | 0.0288 | 51.86 ms | 67.90 ms | 75.87 ms |
| Corpus-wide *(73 contracts unscoped)* | Dense + Reranker | 8.0% | 0.0443 | 119.40 ms | 165.28 ms | 187.62 ms |

Cross-encoder reranking delivers **`+8.0 pp` Recall@5 (`+30.0%` relative MRR@5)** while staying well under **`300 ms` p95** (`183.43 ms` on CUDA).

## Fine-tuning (QLoRA training completed; span-eval pending)

`fine_tuning/` contains a contract-disjoint CUAD QLoRA pipeline for `google/gemma-2-2b-it` (4-bit NF4, LoRA `r=16, alpha=32`, **`20.77M` trainable params = `0.788%`**, `fp16` on Tesla T4). Data prep (`prepare_dataset.py`) downloads CUAD v1 directly and splits by contract title (`408` train / `102` disjoint held-out contracts) with zero contract leakage.

Measured 3-epoch T4 training curve (`3,600` train / `400` eval clauses, `1,350` steps, `3h 10m` wall time):

| Stage | Loss | Mean Token Accuracy |
|---|---:|---:|
| Step 10 (start) | 2.488 | 54.21% |
| Epoch 1 (eval) | 0.2078 | 94.70% |
| **Epoch 2 (eval, best checkpoint)** | **0.0984** | **97.60%** |
| Epoch 3 (eval) | 0.1003 | 97.63% |

`scripts/eval_cuad_qlora.py` (Token F1 + paired bootstrap 95% CI, Exact Match, ROUGE-L on `200` held-out clauses) is implemented and ready in `fine_tuning/colab_qlora_cuad.ipynb`. The adapter was not persisted before Colab's free-tier session limit expired, so post-hoc Base vs. QLoRA span-extraction F1/EM/ROUGE-L deltas have not been measured yet.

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

- **Reranker opt-in by default in Compose.** Cross-encoder reranking (`ENABLE_RERANKER=true`) is implemented in `vector_store.py` and benchmarked on CUDA (`183.43 ms` p95 across `2,838` chunks); default remains `false` for CPU-only laptops.
- **No Base vs. QLoRA span-extraction delta yet.** The 3-epoch T4 training run reached `0.0984` eval loss (`97.6%` token acc), but Colab's free-tier limit recycled the VM before `eval_cuad_qlora.py` saved Token F1 / EM / ROUGE-L deltas.
- **Slow on CPU.** Full answers take about a minute on a laptop CPU. Options: a GPU build of llama.cpp, streaming tokens, or skipping the router for obvious document questions.
- **Retries do not fire.** The `tenacity` decorators on the LLM and web-search calls wrap functions that catch their own exceptions and return an error string, so no retry is ever triggered. These functions need to re-raise.
- **The cache stores failures.** Error answers (for example when llama.cpp is down) are cached for an hour like normal answers. The cache is also per-process and in-memory.
- **Health check is shallow.** `llm_ready` is always `true`; it does not ping the llama.cpp server.
- **No auth or multi-tenancy.** CORS is open (`*`), and any client can upload or delete documents.

## Tech stack

FastAPI, Uvicorn, Pydantic · ChromaDB, sentence-transformers (BAAI/bge-small-en-v1.5) · llama.cpp server, Gemma-2-2B-it Q4_K_M · PyMuPDF · numexpr, duckduckgo-search · cachetools, tenacity, loguru · Docker Compose · pytest, GitHub Actions · PyTorch, PEFT, TRL (fine-tuning pipeline)
