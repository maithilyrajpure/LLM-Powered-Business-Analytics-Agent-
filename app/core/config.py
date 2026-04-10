from pydantic_settings import BaseSettings
from typing import List, Optional


class Settings(BaseSettings):
    # Application
    APP_NAME: str = "LLM Analytics Agent"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    SECRET_KEY: str = "change-me-in-production-32-chars-min"
    API_PREFIX: str = "/api/v1"

    # Database (Supabase or local PostgreSQL — same format)
    DATABASE_URL: str = "postgresql+asyncpg://postgres:password@localhost:5432/analytics_db"
    DATABASE_URL_SYNC: str = "postgresql://postgres:password@localhost:5432/analytics_db"

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # LLM — Groq or OpenAI (controlled by LLM_BASE_URL)
    # For Groq:  set LLM_BASE_URL=https://api.groq.com/openai/v1
    # For OpenAI: leave LLM_BASE_URL empty
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "llama-3.3-70b-versatile"
    LLM_BASE_URL: str = "https://api.groq.com/openai/v1"

    # Embeddings — "local" uses sentence-transformers (free, no API key)
    #            — "openai" uses OpenAI text-embedding-3-small (paid)
    EMBEDDING_PROVIDER: str = "local"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Vector dimension MUST match your embedding model:
    #   all-MiniLM-L6-v2        → 384
    #   text-embedding-3-small  → 1536
    VECTOR_DIMENSION: int = 384
    SIMILARITY_THRESHOLD: float = 0.75

    # CORS
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:8000"]

    # JWT
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    ALGORITHM: str = "HS256"

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
