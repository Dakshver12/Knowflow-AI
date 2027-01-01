# KnowFlow-AI

A grounded RAG (Retrieval-Augmented Generation) study assistant that answers questions exclusively from your uploaded PDF, TXT, and Markdown documents, with verifiable inline source citations, conversation sessions, real SSE streaming, and an evaluation dashboard.

## Overview

- **Grounded Q&A with Citations**: Answers cite retrieved source chunks using clickable `[n]` chips linked to full chunk text and surrounding context.
- **Explicit Abstention**: When uploaded documents do not contain enough evidence, the assistant refuses with `"I can't find this in your documents."` rendered in a distinct refusal state.
- **Hybrid Retrieval + Optional Reranking**: Combines dense FAISS vector search and sparse BM25 retrieval fused via Reciprocal Rank Fusion (RRF), with an optional cross-encoder reranker (`BAAI/bge-reranker-base`).
- **Real Token Streaming**: `POST /query/stream` runs retrieval first, emits a `metadata` SSE event, streams real provider tokens via `token` events, and finishes with a `done` event containing parsed citations, token counts, and latency.
- **Persistent Sessions**: Multi-turn chat sessions stored in SQLite with full per-message citation persistence (`citations_json`), auto-generated titles, rename, and delete.
- **Grounded Quiz Generation**: `POST /quiz` builds multiple-choice and short-answer questions from selected documents. Each question carries a verbatim evidence quote that the server verifies against the stored chunk text; questions that fail validation are discarded and counted, so groundedness is checked in code rather than trusted from the model. The `/quiz` page lets you take the quiz and open each question's source.
- **Evaluation Harness & Dashboard**: CLI runner (`eval/run.py`) outputting per-run JSON metrics and a React `/eval` dashboard with charts and side-by-side run comparisons.

## Architecture

```mermaid
flowchart LR
  subgraph FE["Frontend (React + Vite + TypeScript)"]
    UI["Chat / Documents / Eval Pages"]
    SP["Source Panel"]
  end

  subgraph BE["Backend (FastAPI)"]
    API["REST + POST SSE API"]
    ING["Extractor & Chunker"]
    RET["Hybrid Retriever (FAISS + BM25 + RRF)"]
    RNK["Optional Cross-Encoder Reranker"]
    RW["Query Rewriter & LRU Cache"]
    LLM["LLM Wrapper (Anthropic / OpenAI-compatible)"]
    CP["Citation Parser & Refusal Detector"]
  end

  subgraph STORE["Storage"]
    DB["SQLite (documents, chunks, sessions, messages)"]
    FAISS["FAISS Vector Index"]
    BM25["BM25 Index (pickle)"]
    EVAL["eval/results/run_*.json"]
  end

  UI -- "upload / query / stream" --> API
  SP -- "GET /chunks/{id}" --> API
  API --> ING
  ING --> DB
  ING --> FAISS
  ING --> BM25
  API --> RW
  RW --> RET
  RET --> FAISS
  RET --> BM25
  RET --> RNK
  RNK --> LLM
  LLM -- "stream tokens" --> CP
  CP -- "SSE metadata/token/done" --> UI
  CP --> DB
  API -- "GET /eval/runs" --> EVAL
```

## Quick Start (one command)

| Option | Command | Opens at |
| --- | --- | --- |
| Windows | double-click `start.bat` (or run it in a terminal) | `http://localhost:5173` |
| macOS / Linux | `./start.sh` | `http://localhost:5173` |
| Docker | `docker compose up --build` | `http://localhost` |

On the first run the script creates `backend/.env` from the example and stops so you can add your API key, then installs dependencies and starts both servers. If port 8000 is blocked on your machine (`WinError 10013`), change `BACKEND_PORT` at the top of `start.bat`.

The backend (Python API) and frontend (React app) are separate processes by design; the scripts just start both for you. The manual steps are below.

## Setup

### Prerequisites

- Python 3.11+
- Node.js 18+ (tested with Node 24) and npm
- An API key for Anthropic or OpenAI (for live generation and non-dry-run evaluation)

### 1. Backend

```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
# If using OpenAI instead of Anthropic:
# pip install openai

cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY (or OPENAI_API_KEY and LLM_PROVIDER=openai)

uvicorn app.main:app --reload --port 8000
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### 2. Frontend

```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

Open `http://localhost:5173`. In development, Vite also proxies `/documents`, `/query`, `/quiz`, `/sessions`, `/chunks`, `/eval`, and `/health` to `http://localhost:8000` (browser page loads of those paths still get the app). If your backend runs on another port, set `VITE_PROXY_TARGET` in `frontend/.env`, e.g. `VITE_PROXY_TARGET=http://localhost:8001`.

### 3. Docker Compose (Production-like Local Stack)

```bash
# Optional: create backend/.env first with your LLM API key
cp backend/.env.example backend/.env

docker compose up --build
```

- Frontend (Nginx): `http://localhost` (proxies API routes to `backend:8000` with SSE buffering disabled)
- Backend (FastAPI): `http://localhost:8000` (health check at `/health`, persistent data in Docker volume `backend_data`, read-only `./eval/results` mount)

### Continuous Integration

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs on pushes and pull requests to `main`:
- **Backend**: Python 3.12 (CPU PyTorch) + `pytest -v`
- **Frontend**: Node 20 + `npm ci`, `npm run lint`, `npx tsc --noEmit`, `npm test`, and `npm run build`

### Environment Variables

#### Backend (`backend/.env`)

All backend configuration lives in `backend/app/core/settings.py`. Key variables:

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `openai` (use `openai` + `OPENAI_BASE_URL` for Groq or any OpenAI-compatible API) |
| `ANTHROPIC_API_KEY` | `""` | Anthropic API key |
| `ANTHROPIC_MODEL` | `claude-3-5-haiku-20241022` | Anthropic model name |
| `OPENAI_API_KEY` | `""` | OpenAI API key (when `LLM_PROVIDER=openai`) |
| `OPENAI_BASE_URL` | `""` | Optional OpenAI-compatible endpoint, e.g. `https://api.groq.com/openai/v1` |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI-compatible model name |
| `LLM_MAX_TOKENS` | `2048` | Output token cap. Raise to 2048-4096 for reasoning models and quizzes |
| `QUIZ_MAX_QUESTIONS` | `15` | Upper bound on questions per quiz request |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers embedding model |
| `FAISS_INDEX_TYPE` | `hnsw` | `hnsw` or `flat` |
| `HYBRID_RETRIEVAL` | `true` | Enable BM25 + dense RRF fusion |
| `RERANKER_ENABLED` | `false` | Enable cross-encoder reranking |
| `RETRIEVAL_TOP_K` | `6` | Default number of chunks retrieved |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Chunk size and overlap in characters. Changing these requires re-uploading documents |
| `CONTEXT_NEIGHBOR_WINDOW` | `1` | Neighbouring chunks added each side of a retrieved chunk before generation (`0` = off) |
| `MAX_CONTEXT_CHARS` | `14000` | Character budget for all context sent to the LLM |
| `RETRIEVAL_MIN_SCORE` | `0.30` | Minimum dense similarity score |
| `CACHE_ENABLED` | `true` | In-memory LRU query result cache |
| `DB_URL` | `sqlite:///data/rag.db` | SQLAlchemy database URL |
| `EVAL_RESULTS_DIR` | `../eval/results` | Directory read by `GET /eval/runs` |
| `CORS_ORIGINS` | `http://localhost:5173` | Allowed CORS origins (comma-separated string or JSON list) |
| `MAX_UPLOAD_SIZE_MB` | `50` | Maximum uploaded file size |

#### Frontend (`frontend/.env`)

| Variable | Default | Description |
| --- | --- | --- |
| `VITE_API_URL` | `http://localhost:8000` | Base URL for backend API requests (leave empty to rely on Vite dev proxy / same-origin reverse proxy) |

### Running Tests & Checks

```bash
# Backend unit & API tests
cd backend
pytest -v

# Frontend tests, lint, typecheck, and build
cd frontend
npm test
npm run lint
npx tsc --noEmit
npm run build
```

### Running Evaluation

From the repository root:

```bash
# Full evaluation against a real configured LLM:
python -m eval.run

# Dry run (MockLLM, no API key required — groundedness/abstention are NOT meaningful):
python -m eval.run --dry-run
```

Results are written to `eval/results/run_<timestamp>_<name>.json` and displayed automatically on the `/eval` dashboard.

## Troubleshooting: incomplete answers

If answers miss information that is in your documents, work through these in order:

1. **Look for the amber "cut off" notice under the answer.** It means the model hit `LLM_MAX_TOKENS` mid-answer. Reasoning models (for example `gpt-oss-20b`) spend part of that limit on thinking, so raise it to 4096.
2. **Check your `backend/.env`.** Values there override the code defaults. An `.env` created from an older `.env.example` keeps `CHUNK_SIZE=512`, `RETRIEVAL_TOP_K=5` and `LLM_MAX_TOKENS=1024`.
3. **Re-upload your documents after changing `CHUNK_SIZE` / `CHUNK_OVERLAP`.** Existing documents keep the chunks they were indexed with.
4. **Ask narrower questions.** Retrieval returns the few passages most similar to the question, so "explain the whole chapter" cannot see the whole chapter. Ask for one topic at a time, or raise `top_k` in the chat's advanced settings.
5. **Scanned PDFs have no text.** If a PDF is image-only, the upload is rejected with an OCR message; pages without text inside an otherwise normal PDF are skipped and reported.

**How completeness is improved.** Retrieval stays precise with small chunks, then each retrieved chunk is widened with its neighbours from the same document (`CONTEXT_NEIGHBOR_WINDOW`) before the LLM sees it. Touching windows are merged so no text is sent twice, and citations still point at the chunk that matched. The prompt asks the model to cover every relevant detail and to say which part of a question the documents do not answer, instead of refusing outright.

## Design Decisions

- **Backend as Single Source of Truth**: No important application state is persisted in `localStorage`. Documents, sessions, chat history, citations, and evaluation runs all live in the backend.
- **Per-Message Full Citation Persistence**: Assistant `ChatMessage` rows store full citation JSON in `citations_json` (in addition to `citation_chunk_ids`) via an idempotent SQLite migration in `init_db()`. Reopening a session restores exact citation chips without re-running retrieval.
- **Hybrid Retrieval with RRF**: Dense semantic search captures paraphrases while BM25 catches exact terminology, acronyms, and identifiers. Reciprocal Rank Fusion combines both rankings without requiring score calibration.
- **Fetch + ReadableStream for SSE**: `POST /query/stream` uses `fetch` + `ReadableStream` with an `AbortController` because browser `EventSource` only supports `GET` requests. The backend runs sync provider stream iterators off the event loop (`asyncio.to_thread`) and checks client disconnect status to stop early.
- **Strict Grounding & Safe Refusal**: Out-of-range `[n]` citation markers are dropped during parsing, and refusals trigger a distinct visual callout so users never mistake an abstention for a supported answer.
- **Centralized Settings & Restricted CORS**: All tunables stay in `backend/app/core/settings.py`, and CORS defaults to `http://localhost:5173` rather than `*`.

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Health check |
| `POST` | `/documents` | Upload and ingest PDF, TXT, or MD |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{id}` | Delete a document and its chunks/vectors |
| `POST` | `/query` | Non-streaming RAG query |
| `POST` | `/quiz` | Generate grounded MCQ / short-answer questions (each with citation + verified evidence quote) |
| `POST` | `/query/stream` | Streaming SSE RAG query (`metadata`, `token`, `done`, `error`) |
| `POST` | `/sessions` | Create a chat session |
| `GET` | `/sessions` | List chat sessions |
| `GET` | `/sessions/{id}` | Get session messages with persisted citations |
| `PATCH` | `/sessions/{id}` | Rename a chat session |
| `DELETE` | `/sessions/{id}` | Delete a chat session |
| `GET` | `/chunks/{chunk_id}` | Full chunk text with adjacent previous/next chunks |
| `GET` | `/eval/runs` | List evaluation run summaries (newest first) |
| `GET` | `/eval/runs/{run_id}` | Get full evaluation run JSON |

## Evaluation Results

> **TODO:** Run `python -m eval.run` with a real LLM provider API key (not `--dry-run`) and record the verified retrieval, groundedness, abstention, token usage, and latency metrics here.

| Run | Config | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | Groundedness | Hallucination Rate | Abstention Acc. | Avg Latency |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *TODO* | *TODO* | *TODO* | *TODO* | *TODO* | *TODO* | *TODO* | *TODO* | *TODO* | *TODO* | *TODO* |

## License

MIT — see [LICENSE](LICENSE). Replace `<YOUR NAME>` in the license file with your name.
