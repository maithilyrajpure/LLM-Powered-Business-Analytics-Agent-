# Atelier AI — Business Analytics Agent

An AI-powered business analytics platform that lets you upload CSV datasets, ask questions in plain English, and get SQL-powered answers, interactive Plotly charts, and generated business insights — all from a single server.

**Stack:** FastAPI · PostgreSQL + pgvector · Groq (LLaMA 3.3 70B) · Sentence Transformers · Alembic · Tailwind CSS

---

## Features

- **Natural Language → SQL** — Ask questions like *"What were the top 5 products by revenue last quarter?"* and get instant results
- **AI Chat** — Multi-turn conversational interface with full dataset context
- **Auto Dashboards** — Plotly charts generated automatically from your data
- **Business Insights** — AI-generated insights with semantic search via pgvector
- **Dataset Management** — Upload, preview, and manage CSV datasets
- **JWT Auth** — Secure registration and login
- **Fully Integrated** — Frontend served directly by FastAPI, one server, no CORS issues

---

## Project Structure

```
.
├── app/
│   ├── main.py                   # FastAPI app, middleware, routers, frontend serving
│   ├── api/
│   │   ├── auth.py               # POST /register, /login, GET /me
│   │   ├── datasets.py           # Upload, list, preview, delete CSV datasets
│   │   ├── analytics.py          # NL → SQL, chat, history, dashboard
│   │   └── insights.py           # Generate, list, search, upvote insights
│   ├── services/
│   │   ├── analytics_agent.py    # LangChain agent — NL → SQL → results
│   │   ├── embedding_service.py  # pgvector embeddings via sentence-transformers
│   │   ├── chart_service.py      # Plotly chart generation
│   │   ├── dashboard_service.py  # Auto-dashboard builder
│   │   ├── dataset_service.py    # CSV ingestion → dynamic PG tables
│   │   ├── insight_service.py    # AI insight generation
│   │   ├── nlp_to_sql_service.py # NL → SQL translation
│   │   ├── schema_service.py     # Dataset schema introspection
│   │   └── sql_execution_service.py  # Safe SQL execution
│   ├── models/
│   │   ├── models.py             # SQLAlchemy ORM models
│   │   └── schemas.py            # Pydantic request/response schemas
│   └── core/
│       ├── config.py             # Pydantic Settings (reads .env)
│       ├── database.py           # Async engine, session factory
│       └── security.py          # JWT, bcrypt, auth dependency
├── static/
│   └── frontend/                 # Integrated HTML frontend (served by FastAPI)
│       ├── index.html            # Entry point — redirects to login or dashboard
│       ├── login.html            # Login page
│       ├── register.html         # Registration page
│       ├── dashboard.html        # KPIs, dataset list, recent queries
│       ├── datasets.html         # Upload, browse, preview datasets
│       ├── analytics.html        # NL query engine + Plotly charts
│       ├── chat.html             # Multi-turn AI chat
│       ├── insights.html         # AI insights browser
│       └── api.js                # Shared fetch wrappers, auth, utilities
├── alembic/
│   ├── env.py
│   └── versions/
│       └── 001_initial.py        # Full schema with pgvector
├── alembic.ini
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── run.py                        # python run.py → uvicorn with reload
└── .env.example                  # Copy to .env and fill in secrets
```

---

## Quick Start

### Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.10+ | |
| PostgreSQL | 14+ | Or use Supabase free tier |
| Groq API Key | — | Free at [console.groq.com](https://console.groq.com) |

### 1. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and set these required values:

```env
# Groq API key — free at https://console.groq.com
OPENAI_API_KEY=gsk_your_groq_key_here

# Supabase (recommended) or local PostgreSQL
DATABASE_URL=postgresql+asyncpg://postgres.[ref]:[password]@aws-0-[region].pooler.supabase.com:6543/postgres
DATABASE_URL_SYNC=postgresql://postgres.[ref]:[password]@aws-0-[region].pooler.supabase.com:5432/postgres

# Random 32+ character secret
SECRET_KEY=change-me-to-something-random-here!!
```

Everything else has working defaults.

### 2. Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> The local embedding model (`all-MiniLM-L6-v2`, ~90 MB) downloads automatically on first run and is cached locally.

### 3. Run database migrations

```bash
alembic upgrade head
```

If using Supabase, first enable the pgvector extension in the SQL editor:
```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

### 4. Start the server

```bash
python run.py
```

Or with uvicorn directly:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open the app

Visit **http://localhost:8000** — register an account and start uploading datasets.

---

## Pages

| Page | URL |
|------|-----|
| Login | http://localhost:8000/login |
| Register | http://localhost:8000/register |
| Dashboard | http://localhost:8000/dashboard |
| Datasets | http://localhost:8000/datasets-page |
| Analytics | http://localhost:8000/analytics-page |
| Chat | http://localhost:8000/chat |
| Insights | http://localhost:8000/insights-page |
| API Docs (Swagger) | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

---

## API Reference

All endpoints are prefixed with `/api/v1`.

### Auth
| Method | Path | Description |
|--------|------|-------------|
| POST | `/auth/register` | Create account, returns JWT |
| POST | `/auth/login` | Login, returns JWT |
| GET | `/auth/me` | Current user profile |

### Datasets
| Method | Path | Description |
|--------|------|-------------|
| POST | `/datasets/upload` | Upload a CSV file |
| GET | `/datasets/` | List your datasets |
| GET | `/datasets/{id}` | Dataset metadata |
| GET | `/datasets/{id}/preview` | First N rows |
| DELETE | `/datasets/{id}` | Delete a dataset |

### Analytics
| Method | Path | Description |
|--------|------|-------------|
| POST | `/analytics/query` | Natural language → SQL → result |
| GET | `/analytics/history` | Query history |
| GET | `/analytics/query/{id}` | Single query detail |
| POST | `/analytics/chat` | Conversational AI with data context |
| POST | `/analytics/search` | Semantic dataset search |
| GET | `/analytics/dashboard/{id}` | Auto-generated dashboard |

### Insights
| Method | Path | Description |
|--------|------|-------------|
| GET | `/insights/` | List all insights |
| POST | `/insights/generate` | Generate new AI insight |
| GET | `/insights/similar` | Semantic similarity search |
| POST | `/insights/{id}/upvote` | Upvote an insight |

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SECRET_KEY` | *(required)* | JWT signing secret — use a random 32+ char string |
| `DATABASE_URL` | `postgresql+asyncpg://...` | Async DB URL for SQLAlchemy runtime |
| `DATABASE_URL_SYNC` | `postgresql://...` | Sync DB URL for Alembic + pandas |
| `OPENAI_API_KEY` | *(required)* | Groq API key (or OpenAI key) |
| `OPENAI_MODEL` | `llama-3.3-70b-versatile` | LLM model name |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Set empty for OpenAI |
| `EMBEDDING_PROVIDER` | `local` | `local` (free) or `openai` (paid) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model |
| `VECTOR_DIMENSION` | `384` | Must match embedding model output |
| `ALLOWED_ORIGINS` | `["http://localhost:8000"]` | CORS origins |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | JWT expiry |

### Using OpenAI instead of Groq

```env
OPENAI_API_KEY=sk-proj-your-openai-key
OPENAI_MODEL=gpt-4o
LLM_BASE_URL=                          # leave empty for OpenAI
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small
VECTOR_DIMENSION=1536
```

> If you change `VECTOR_DIMENSION`, re-run migrations and re-upload all datasets.

---

## Docker

```bash
docker-compose up --build
```

This starts the API server. Configure your `.env` before running — the database should be Supabase or an external PostgreSQL instance with pgvector enabled.

---

## Database Schema

| Table | Purpose |
|-------|---------|
| `users` | Registered users with bcrypt-hashed passwords |
| `datasets` | Metadata for uploaded CSV datasets |
| `data_embeddings` | `vector(384)` embeddings for semantic dataset search |
| `analytics_queries` | Full history of NL queries, generated SQL, and results |
| `business_insights` | AI-generated insights with `vector(384)` embeddings |

### Migrations

```bash
alembic upgrade head          # Apply all migrations
alembic downgrade -1          # Roll back one step
alembic revision --autogenerate -m "your change"   # New migration after editing models
```

---

## Troubleshooting

**`Database unavailable` on startup**
→ Check `DATABASE_URL` in `.env`. For Supabase, make sure the project is not paused.

**`pgvector` extension error**
→ Run `CREATE EXTENSION IF NOT EXISTS vector;` in your Supabase SQL editor.

**Embedding model slow on first request**
→ Expected — the model (~90 MB) downloads once and is cached locally after that.

**Port already in use**
→ `uvicorn app.main:app --port 8001`

**Groq rate limit errors**
→ Groq free tier has generous limits. If hit, add a delay or switch to `gpt-4o-mini` with an OpenAI key.