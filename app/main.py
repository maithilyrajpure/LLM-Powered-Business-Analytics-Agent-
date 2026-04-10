"""
LLM-Powered Business Analytics Agent
=====================================
FastAPI application entry point.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.core.database import init_db, check_db_connection
from app.api import auth, datasets, analytics, insights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# Path to the bundled frontend
FRONTEND_DIR = Path(__file__).parent.parent / "static" / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up LLM Analytics Agent...")
    if await check_db_connection():
        await init_db()
        logger.info("Database ready")
    else:
        logger.warning("Database unavailable — running in limited mode")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "AI-powered business analytics: NL queries → SQL → insights → Plotly dashboards. "
        "Powered by LangChain, OpenAI, FastAPI, PostgreSQL + pgvector."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── Middleware ────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# ── Routers ───────────────────────────────────────────────────────────────────

for router in [auth.router, datasets.router, analytics.router, insights.router]:
    app.include_router(router, prefix=settings.API_PREFIX)

# ── Health & meta ─────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    db_ok = await check_db_connection()
    return {
        "status": "healthy" if db_ok else "degraded",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "database": "connected" if db_ok else "unavailable",
    }


# ── Frontend — serve static HTML pages ───────────────────────────────────────
# Clean URLs without .html extension

@app.get("/", tags=["Frontend"])
async def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")

@app.get("/login", tags=["Frontend"])
async def serve_login():
    return FileResponse(FRONTEND_DIR / "login.html")

@app.get("/register", tags=["Frontend"])
async def serve_register():
    return FileResponse(FRONTEND_DIR / "register.html")

@app.get("/dashboard", tags=["Frontend"])
async def serve_dashboard():
    return FileResponse(FRONTEND_DIR / "dashboard.html")

@app.get("/datasets-page", tags=["Frontend"])
async def serve_datasets_page():
    return FileResponse(FRONTEND_DIR / "datasets.html")

@app.get("/analytics-page", tags=["Frontend"])
async def serve_analytics_page():
    return FileResponse(FRONTEND_DIR / "analytics.html")

@app.get("/chat", tags=["Frontend"])
async def serve_chat():
    return FileResponse(FRONTEND_DIR / "chat.html")

@app.get("/insights-page", tags=["Frontend"])
async def serve_insights_page():
    return FileResponse(FRONTEND_DIR / "insights.html")

# Mount all static assets (api.js, CSS, images, etc.)
if FRONTEND_DIR.exists():
    app.mount("/static/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")

# ── Global exception handler ──────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please try again later."},
    )
