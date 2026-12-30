# Agentic RAG with Self-Correction

A retrieval-augmented question-answering agent that **checks its own work**. Instead of a fixed
retrieve-then-generate pipeline, a LangGraph state machine decides *whether* to search, grades what it
finds, rewrites weak queries, verifies that the answer is grounded in the sources, and **abstains**
rather than guessing when the knowledge base cannot answer.

![Self-correction](docs/screenshots/01-self-correction.png)

## How it works

```mermaid
flowchart TD
    Q([Question]) --> R{route:<br/>needs retrieval?}
    R -- no --> D[direct answer] --> E([Answer])
    R -- yes --> RT[retrieve top-k<br/>from Chroma]
    RT --> RR[rerank]
    RR --> G{grade documents}
    G -- relevant --> GEN[generate with citations]
    G -- none relevant --> RW{rewrites left?}
    RW -- yes --> W[rewrite query] --> RT
    RW -- no / repeated query --> A[abstain]
    GEN --> C{check answer:<br/>grounded? on-topic?<br/>citations valid?}
    C -- ok --> E
    C -- not grounded --> GEN
    C -- off-topic --> RW
    C -- budget spent --> A
    A --> E
```

| Step | What it does |
|---|---|
| **route** | Greetings, thanks and general chat skip retrieval entirely. |
| **retrieve** | Embeds the current query and fetches the top-`RETRIEVAL_K` chunks from Chroma. |
| **rerank** | Re-scores candidates (LLM, lexical, or off) and keeps the best `RERANK_TOP_N`. A failing LLM reranker falls back to lexical scoring. |
| **grade documents** | Keeps only passages that contain facts needed for the question. |
| **rewrite query** | If nothing relevant was found, rewrites the query in the vocabulary of the documents and retrieves again. A repeated query stops the loop. |
| **generate** | Answers using only the passages, with `[n]` citations. |
| **check answer** | An LLM check for grounding and relevance, plus a deterministic check that every `[n]` maps to a real source and that the answer is cited. |
| **abstain** | When budgets are exhausted it says it could not find the answer, instead of hallucinating. |

Loops are bounded by `MAX_REWRITES` and `MAX_REGENERATIONS`. Every question is stored with its full
reasoning trace and shown in the UI.

| Abstains instead of guessing | Skips retrieval for chit-chat |
|---|---|
| ![Abstain](docs/screenshots/02-abstain.png) | ![Direct](docs/screenshots/03-no-retrieval.png) |

![Knowledge base](docs/screenshots/04-knowledge-base.png)
![History](docs/screenshots/05-history.png)

## Stack

- **Orchestration:** LangGraph (state graph with conditional edges), LangChain (chat models, structured output, text splitters)
- **Vector store:** Chroma (persistent, cosine); an in-memory store is used in tests
- **Models:** OpenAI or Google Gemini via `init_chat_model`; embeddings from the same provider
- **Observability:** LangSmith tracing (optional) plus an in-app reasoning trace
- **API:** FastAPI, SQLAlchemy 2, Alembic (SQLite in dev, PostgreSQL in production)
- **Frontend:** React + Vite + TypeScript, calling the API over HTTP

## Quick start

```bash
make install                       # Python 3.12 venv + frontend deps
cp .env.example .env               # add OPENAI_API_KEY (or GOOGLE_API_KEY)
.venv/bin/agentic-rag check        # verify configuration
.venv/bin/agentic-rag load-samples # index the bundled sample handbook
make run                           # API on :8000
make web                           # UI on :5173
```

CLI: `agentic-rag ask "How much PTO do I get?"`, `agentic-rag ingest file.pdf`, `agentic-rag eval`.

### Docker

```bash
cp .env.example .env     # fill in the keys
docker compose up --build   # Postgres, migrations, API (:8000), UI (:8080)
```

## Configuration

All settings come from environment variables (see [.env.example](.env.example)).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER`, `LLM_MODEL` | `openai`, `gpt-4o-mini` | Chat model (`openai` or `google_genai`) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `OPENAI_API_KEY` / `GOOGLE_API_KEY` | blank | Provider credentials |
| `DATABASE_URL` | `sqlite:///data/rag.db` | Documents and query history |
| `CHROMA_DIR` | `data/chroma` | Vector store location |
| `RETRIEVAL_K` / `RERANK_TOP_N` | `8` / `4` | Candidates fetched / kept |
| `RERANKER` | `llm` | `llm`, `lexical` or `none` |
| `MAX_REWRITES` / `MAX_REGENERATIONS` | `2` / `1` | Self-correction budgets |
| `API_KEY` | blank | If set, `/api/*` requires an `X-API-Key` header |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | off | LangSmith tracing |
| `DEMO_MODE` | `false` | Offline deterministic stand-in model for tests and CI. Never use in production. |

## API

| Method | Path | |
|---|---|---|
| POST | `/api/ask` | `{question}` → answer, sources, queries, trace |
| GET | `/api/history`, `/api/history/{id}` | Past questions with traces |
| GET / POST | `/api/documents` | List / upload (PDF, Markdown, text) |
| DELETE | `/api/documents/{id}` | Remove a document and its vectors |
| GET | `/api/config`, `/health` | Settings summary / liveness |

## Evaluation

`agentic-rag eval` runs [data/eval/cases.json](data/eval/cases.json): answerable questions (must cite the
right file and contain the expected facts), unanswerable questions (must abstain) and chit-chat (must skip
retrieval). It exits non-zero on any failure, so it can gate CI. In CI it runs against the offline
stand-in model, which checks the graph, retrieval and abstention logic but says nothing about real LLM
quality. Run it with real keys to measure your model.

## Project layout

```
src/agentic_rag/   graph.py (LangGraph), rerank.py, prompts.py, service.py, vectorstore.py, ingest.py, api/, cli.py
frontend/          React + Vite + TypeScript UI
migrations/        Alembic
data/samples/      fictional company handbook for demos
data/eval/         labelled evaluation cases
tests/             pytest suite
```

## Security notes

- Questions and retrieved passages are wrapped in tags and treated as data in every prompt, to resist prompt injection from uploaded documents.
- Uploads are validated for type and size; duplicates are rejected by content hash.
- Citations are validated deterministically, so an answer cannot cite a source that was not retrieved.

## Testing

```bash
make test   # 24 backend tests (pytest) + 5 frontend tests (vitest)
make lint
```

Tests cover every graph branch and loop bound with a scripted model, both vector stores, ingestion,
reranking fallbacks, the API and auth. They never call a real LLM. The real-provider code paths are
standard LangChain calls but are not exercised by the test suite.

## License

MIT
