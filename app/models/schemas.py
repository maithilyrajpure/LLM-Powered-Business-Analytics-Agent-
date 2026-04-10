from pydantic import BaseModel, EmailStr, Field, ConfigDict
from typing import Optional, List, Any, Dict
from datetime import datetime
from uuid import UUID
from enum import Enum


# ─── Auth ────────────────────────────────────────────────────────────────────

class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)
    full_name: Optional[str] = None


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    email: str
    full_name: Optional[str]
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


# ─── Dataset ─────────────────────────────────────────────────────────────────

class DatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: Optional[str] = None


class DatasetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str
    description: Optional[str]
    schema_info: Optional[Dict[str, Any]]
    row_count: int
    table_name: Optional[str]
    created_at: datetime


class ColumnInfo(BaseModel):
    name: str
    dtype: str
    sample_values: List[Any]
    null_count: int
    unique_count: int


class DatasetSchema(BaseModel):
    dataset_id: UUID
    columns: List[ColumnInfo]
    row_count: int
    summary_stats: Optional[Dict[str, Any]] = None


# ─── Analytics Query ─────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    dataset_id: UUID
    include_chart: bool = True
    chart_type: Optional[str] = None   # bar, line, pie, scatter, heatmap


class QueryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    natural_language_query: str
    generated_sql: Optional[str]
    insight_text: Optional[str]
    query_result: Optional[Dict[str, Any]]
    chart_config: Optional[Dict[str, Any]]
    status: str
    execution_time_ms: Optional[float]
    tokens_used: Optional[int]
    created_at: datetime


class QueryHistoryResponse(BaseModel):
    queries: List[QueryResponse]
    total: int
    page: int
    page_size: int


# ─── Insights ────────────────────────────────────────────────────────────────

class InsightResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    title: str
    insight_text: str
    category: Optional[str]
    tags: Optional[List[str]]
    upvotes: int
    created_at: datetime


class SemanticSearchRequest(BaseModel):
    query: str = Field(min_length=3)
    dataset_id: Optional[UUID] = None
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class SemanticSearchResult(BaseModel):
    content: str
    content_type: str
    similarity_score: float
    metadata: Optional[Dict[str, Any]]


class SemanticSearchResponse(BaseModel):
    results: List[SemanticSearchResult]
    query: str
    total_found: int


# ─── Dashboard ───────────────────────────────────────────────────────────────

class DashboardMetric(BaseModel):
    label: str
    value: Any
    change: Optional[float] = None
    change_direction: Optional[str] = None   # "up" | "down" | "neutral"
    unit: Optional[str] = None


class DashboardResponse(BaseModel):
    dataset_id: UUID
    dataset_name: str
    metrics: List[DashboardMetric]
    charts: List[Dict[str, Any]]
    insights: List[InsightResponse]
    generated_at: datetime


# ─── Chat Agent ──────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str                          # "user" | "assistant"
    content: str
    timestamp: Optional[datetime] = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    dataset_id: UUID
    conversation_history: Optional[List[ChatMessage]] = []
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    session_id: str
    message: str
    sql_used: Optional[str] = None
    data_summary: Optional[Dict[str, Any]] = None
    chart_config: Optional[Dict[str, Any]] = None
    follow_up_questions: List[str] = []
    tokens_used: int = 0


# ─── NLP Query (new flat endpoint) ───────────────────────────────────────────

class NLQueryRequest(BaseModel):
    """Request body for POST /api/v1/analytics/query (NLP → SQL → result)."""
    question: str = Field(
        min_length=3,
        max_length=2000,
        description="Natural language question about the dataset.",
        examples=["What are the top 5 products by total revenue?"],
    )
    dataset_id: UUID = Field(description="UUID of the dataset to query.")
    include_chart: bool = Field(
        default=True,
        description="When true, a Plotly chart config is generated and returned.",
    )


class NLQueryResponse(BaseModel):
    """Response for the NLP → SQL pipeline."""
    query_id: UUID = Field(description="Persisted AnalyticsQuery record ID.")
    question: str
    generated_sql: Optional[str] = Field(
        description="The PostgreSQL SELECT query generated by the LLM."
    )
    result: Optional[Dict[str, Any]] = Field(
        description=(
            "Query execution result with keys: columns, rows, row_count, "
            "truncated, execution_ms."
        )
    )
    insight_text: Optional[str] = Field(
        default=None,
        description=(
            "A 2–3 sentence business insight generated by the LLM after "
            "query execution. Explains the key trend or observation in "
            "plain business language. None if generation failed or was skipped."
        ),
    )
    chart_config: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Plotly-compatible chart config with keys: chart_type, data, layout. "
            "Pass data and layout directly to Plotly.newPlot(). "
            "None if include_chart=False or chart generation failed."
        ),
    )
    status: str = Field(description="completed | failed | processing")
    error: Optional[str] = Field(
        default=None,
        description="Error message if status is 'failed'.",
    )
    execution_time_ms: Optional[float] = None
