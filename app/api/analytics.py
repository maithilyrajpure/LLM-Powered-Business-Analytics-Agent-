"""
Analytics API
-------------
Endpoints:
  POST /api/v1/analytics/query          ← NEW: NLP → SQL → result (core feature)
  GET  /api/v1/analytics/history
  GET  /api/v1/analytics/query/{id}
  POST /api/v1/analytics/chat
  POST /api/v1/analytics/search
  GET  /api/v1/analytics/dashboard/{id}
"""

import uuid
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from typing import List
from uuid import UUID

from app.core.database import get_db
from app.core.security import get_current_user
from app.services.analytics_agent import analytics_agent
from app.services.dashboard_service import dashboard_service
from app.models.models import AnalyticsQuery, Dataset, QueryStatus
from app.models.schemas import (
    QueryRequest, QueryResponse, QueryHistoryResponse,
    ChatRequest, ChatResponse,
    SemanticSearchRequest, SemanticSearchResponse, SemanticSearchResult,
    NLQueryRequest, NLQueryResponse,
)
from app.services.embedding_service import embedding_service

router = APIRouter(prefix="/analytics", tags=["Analytics"])


# ═══════════════════════════════════════════════════════════════════════════════
# NEW: NLP → SQL → Execute → Result
# ═══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/query",
    response_model=NLQueryResponse,
    summary="NLP → SQL → Result",
    description=(
        "Convert a natural-language question into a PostgreSQL query, "
        "execute it against the specified dataset, and return the SQL "
        "and result set."
    ),
    status_code=status.HTTP_200_OK,
)
async def nl_query(
    payload: NLQueryRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    **Core analytics endpoint.**

    - Accepts a plain-English `question` and a `dataset_id`.
    - Uses the dataset schema as LLM context (no hallucinated columns).
    - Returns the generated SQL **and** the query result.

    Example request body:
    ```json
    {
      "question": "What are the top 5 products by total revenue?",
      "dataset_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6"
    }
    ```
    """
    record = await analytics_agent.process_analytics_query(
        db,
        user_id=current_user["user_id"],
        dataset_id=payload.dataset_id,
        question=payload.question,
        include_chart=payload.include_chart,
    )

    return NLQueryResponse(
        query_id=record.id,
        question=record.natural_language_query,
        generated_sql=record.generated_sql,
        result=record.query_result,
        insight_text=record.insight_text,
        chart_config=record.chart_config,
        status=record.status.value if record.status else "unknown",
        error=record.error_message,
        execution_time_ms=record.execution_time_ms,
    )


# ── Query history ──────────────────────────────────────────────────────────────

@router.get("/history", response_model=QueryHistoryResponse)
async def query_history(
    dataset_id: UUID = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    stmt = select(AnalyticsQuery).where(
        AnalyticsQuery.user_id == current_user["user_id"]
    )
    if dataset_id:
        stmt = stmt.where(AnalyticsQuery.dataset_id == dataset_id)

    total = (
        await db.execute(select(func.count()).select_from(stmt.subquery()))
    ).scalar()

    stmt = (
        stmt.order_by(AnalyticsQuery.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    queries = list((await db.execute(stmt)).scalars().all())

    return QueryHistoryResponse(
        queries=[QueryResponse.model_validate(q) for q in queries],
        total=total,
        page=page,
        page_size=page_size,
    )


# ── Single query detail ────────────────────────────────────────────────────────

@router.get("/query/{query_id}", response_model=QueryResponse)
async def get_query(
    query_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    q = (
        await db.execute(
            select(AnalyticsQuery).where(
                AnalyticsQuery.id == query_id,
                AnalyticsQuery.user_id == current_user["user_id"],
            )
        )
    ).scalar_one_or_none()
    if not q:
        raise HTTPException(status_code=404, detail="Query not found")
    return QueryResponse.model_validate(q)


# ── Chat ───────────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    session_id = payload.session_id or str(uuid.uuid4())
    history = [m.model_dump() for m in (payload.conversation_history or [])]

    result = await analytics_agent.chat_with_data(
        db,
        user_id=current_user["user_id"],
        dataset_id=payload.dataset_id,
        message=payload.message,
        history=history,
        session_id=session_id,
    )
    return ChatResponse(**result)


# ── Semantic search ────────────────────────────────────────────────────────────

@router.post("/search", response_model=SemanticSearchResponse)
async def semantic_search(
    payload: SemanticSearchRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    results = await embedding_service.semantic_search_datasets(
        db,
        query=payload.query,
        dataset_id=payload.dataset_id,
        top_k=payload.top_k,
        threshold=payload.similarity_threshold,
    )
    return SemanticSearchResponse(
        results=[SemanticSearchResult(**r) for r in results],
        query=payload.query,
        total_found=len(results),
    )


# ── Auto-dashboard ─────────────────────────────────────────────────────────────

@router.get("/dashboard/{dataset_id}")
async def auto_dashboard(
    dataset_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    import pandas as pd
    from sqlalchemy import text
    from datetime import datetime

    dataset = (
        await db.execute(
            select(Dataset).where(
                Dataset.id == dataset_id,
                Dataset.owner_id == current_user["user_id"],
            )
        )
    ).scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    result = await db.execute(
        text(f'SELECT * FROM "{dataset.table_name}" LIMIT 5000')
    )
    rows = result.fetchall()
    cols = list(result.keys())
    df = pd.DataFrame([dict(zip(cols, r)) for r in rows])

    charts = dashboard_service.build_auto_dashboard(df, dataset.name)
    kpis = dashboard_service.compute_kpi_metrics(df)

    return {
        "dataset_id": str(dataset_id),
        "dataset_name": dataset.name,
        "metrics": kpis,
        "charts": charts,
        "generated_at": datetime.utcnow().isoformat(),
    }
