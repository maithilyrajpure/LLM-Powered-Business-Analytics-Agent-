# Business Analytics Agent — Refactored

FastAPI backend with PostgreSQL + pgvector, JWT auth, CSV ingestion, and stub hooks for AI features.

---

## Project Structure

```
.
├── app/
│   ├── main.py               # FastAPI app, middleware, router registration
│   ├── api/
│   │   ├── auth.py           # POST /register, /login, GET /me
│   │   ├── datasets.py       # Upload, list, preview, delete CSV datasets
│   │   ├── analytics.py      # NL query, chat, history, semantic search, dashboard
│   │   └── insights.py       # List, search, upvote business insights
│   ├── services/
│   │   ├── dataset_service.py   # CSV ingestion → dynamic PG tables
│   │   ├── analytics_agent.py   # Stub — LangChain agent goes here
│   │   ├── embedding_service.py # Stub — pgvector embedding ops go here
│   │   └── dashboard_service.py # Stub — Plotly chart builder goes here
│   ├── models/
│   │   ├── models.py         # SQLAlchemy ORM models
│   │   └── schemas.py        # Pydantic request/response schemas
│   └── core/
│       ├── config.py         # Pydantic Settings (reads .env)
│       ├── database.py       # Async engine, session factory, init_db()
│       └── security.py       # JWT, bcrypt, get_current_user dependency
├── alembic/
│   ├── env.py                # Async-aware migration runner
│   ├── script.py.mako        # Migration template
│   └── versions/
│       └── 001_initial.py    # Full initial schema with pgvector
├── alembic.ini
├── docker-compose.yml        # Postgres (pgvector/pgvector:pg16) + Redis + API
├── Dockerfile
├── requirements.txt
├── run.py                    # python run.py → uvicorn with reload
└── .env.example              # Copy to .env and fill in secrets
```

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- Docker & Docker Compose (for the database)
- `pip install -r requirements.txt`

### 2. Environment

```bash
cp .env.example .env
# Edit .env — at minimum set SECRET_KEY to a random string
```

### 3. Start the database

```bash
docker compose up db redis -d
```

This starts `pgvector/pgvector:pg16` (PostgreSQL 16 with the `vector` extension pre-installed).

### 4. Run migrations

```bash
alembic upgrade head
```

### 5. Start the API

```bash
python run.py
# or: uvicorn app.main:app --reload
```

API docs available at: http://localhost:8000/docs

---

## Running everything with Docker

```bash
docker compose up --build
```

The `api` service runs `alembic upgrade head` before starting uvicorn.

---

## Database

### Connection

Settings are read from `.env` via `app/core/config.py`:

| Variable | Description |
|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://...` — used by SQLAlchemy at runtime |
| `DATABASE_URL_SYNC` | `postgresql://...` — used by Alembic & pandas bulk inserts |

### Migrations

```bash
# Apply all migrations
alembic upgrade head

# Create a new migration after editing models
alembic revision --autogenerate -m "describe your change"

# Roll back one step
alembic downgrade -1
```

### Schema

| Table | Purpose |
|---|---|
| `users` | Registered users with bcrypt passwords |
| `datasets` | Metadata for uploaded CSV datasets |
| `data_embeddings` | `vector(1536)` embeddings for semantic search |
| `analytics_queries` | History of NL queries and their SQL/results |
| `business_insights` | Cached AI insights with `vector(1536)` embeddings |

---

## API Endpoints

All routes are prefixed with `/api/v1`.

### Auth
| Method | Path | Description |
|---|---|---|
| POST | `/auth/register` | Create account, returns JWT |
| POST | `/auth/login` | Login, returns JWT |
| GET | `/auth/me` | Current user profile |

### Datasets
| Method | Path | Description |
|---|---|---|
| POST | `/datasets/upload` | Upload CSV file |
| GET | `/datasets/` | List your datasets |
| GET | `/datasets/{id}` | Dataset detail |
| GET | `/datasets/{id}/preview` | First N rows |
| DELETE | `/datasets/{id}` | Soft-delete dataset |

### Analytics *(AI endpoints return 501 until AI features are added)*
| Method | Path | Description |
|---|---|---|
| POST | `/analytics/query` | NL → SQL → result |
| GET | `/analytics/history` | Query history |
| GET | `/analytics/query/{id}` | Single query detail |
| POST | `/analytics/chat` | Conversational agent |
| POST | `/analytics/search` | Semantic search |
| GET | `/analytics/dashboard/{id}` | Auto-dashboard |

### Insights
| Method | Path | Description |
|---|---|---|
| GET | `/insights/` | List insights |
| GET | `/insights/similar` | Semantic similarity search |
| POST | `/insights/{id}/upvote` | Upvote an insight |

---

## Adding AI Features (Next Step)

The three stub services in `app/services/` are ready to be filled in:

- **`analytics_agent.py`** — implement `process_analytics_query` and `chat_with_data` using LangChain + OpenAI
- **`embedding_service.py`** — implement `index_dataset_schema`, `semantic_search_datasets`, `find_similar_insights` using `text-embedding-3-small` + pgvector cosine search
- **`dashboard_service.py`** — implement `build_chart` and `build_auto_dashboard` using Plotly

Set `OPENAI_API_KEY` in `.env` when ready.
