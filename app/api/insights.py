import logging
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text
from typing import List, Optional
from uuid import UUID

from app.core.database import get_db
from app.core.security import get_current_user
from app.models.models import BusinessInsight, Dataset
from app.models.schemas import InsightResponse
from app.services.embedding_service import embedding_service
from app.services.insight_service import insight_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/insights", tags=["Insights"])


# ── Request schema for insight generation ─────────────────────────────────────

class GenerateInsightRequest(BaseModel):
    query: str
    dataset_id: UUID
    sample_rows: int = 50   # how many dataset rows to feed the LLM


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/", response_model=List[InsightResponse])
async def list_insights(
    dataset_id: Optional[UUID] = Query(None),
    category: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    stmt = select(BusinessInsight).order_by(BusinessInsight.created_at.desc())
    if dataset_id:
        stmt = stmt.where(BusinessInsight.dataset_id == dataset_id)
    if category:
        stmt = stmt.where(BusinessInsight.category == category)
    stmt = stmt.limit(limit)
    insights = list((await db.execute(stmt)).scalars().all())
    return [InsightResponse.model_validate(i) for i in insights]


@router.post("/generate", response_model=InsightResponse)
async def generate_insight(
    payload: GenerateInsightRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Generate a fresh LLM insight for any natural-language query against a dataset.

    - Fetches a sample of real rows from the dataset table
    - Sends them to the LLM alongside the query
    - Persists the result as a BusinessInsight (so /similar can find it later)
    - Returns the insight immediately

    Use this when /similar returns empty — it seeds the insight cache.
    """
    # 1. Verify dataset belongs to this user
    dataset = (await db.execute(
        select(Dataset).where(
            Dataset.id == payload.dataset_id,
            Dataset.owner_id == current_user["user_id"],
            Dataset.is_active == True,
        )
    )).scalar_one_or_none()

    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")

    # 2. Pull a sample of actual rows from the dynamic table
    try:
        sample_result = await db.execute(
            text(f'SELECT * FROM "{dataset.table_name}" LIMIT :n'),
            {"n": payload.sample_rows},
        )
        cols = list(sample_result.keys())
        rows = [dict(zip(cols, r)) for r in sample_result.fetchall()]
    except Exception as exc:
        logger.error(f"[InsightGenerate] Failed to sample dataset table: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Could not read dataset: {exc}")

    if not rows:
        raise HTTPException(status_code=422, detail="Dataset table is empty — nothing to analyse.")

    # 3. Build an exec_result dict that InsightService already knows how to handle
    exec_result = {
        "columns": cols,
        "rows": [list(r.values()) for r in rows],
        "row_count": len(rows),
        "truncated": len(rows) >= payload.sample_rows,
    }

    logger.info(
        f"[InsightGenerate] Generating insight for query={payload.query!r:.80} "
        f"| dataset={dataset.name} | sample_rows={len(rows)}"
    )

    # 4. Call the LLM via InsightService
    insight_text = await insight_service.generate_insight(
        question=payload.query,
        exec_result=exec_result,
    )

    if not insight_text:
        raise HTTPException(
            status_code=502,
            detail="LLM did not return an insight. Check LLM API key / base URL in .env.",
        )

    # 5. Persist as BusinessInsight and embed for future /similar lookups
    #    We need a source_query_id — use a nil UUID since this wasn't from a SQL query
    import uuid as _uuid
    source_query_id = None

    cached = await embedding_service.cache_insight(
        db,
        dataset_id=payload.dataset_id,
        source_query_id=None,   # ✅ FIXED
        title=payload.query[:500],
        insight_text=insight_text,
    )

    if cached is None:
        # Embedding/persist failed — still return the text, just build a transient object
        logger.warning("[InsightGenerate] cache_insight failed; returning transient insight")
        cached = BusinessInsight(
            title=payload.query[:500],
            insight_text=insight_text,
            dataset_id=payload.dataset_id,
            upvotes=0,
        )
        # Give it a real id + timestamp so the response serialises cleanly
        import datetime
        cached.id = _uuid.uuid4()
        cached.created_at = datetime.datetime.now(datetime.timezone.utc)

    await db.flush()
    logger.info(f"[InsightGenerate] Insight generated and cached: {insight_text[:100]!r}")
    return InsightResponse.model_validate(cached)


@router.get("/similar", response_model=List[InsightResponse])
async def find_similar_insights(
    query: str = Query(..., min_length=3),
    top_k: int = Query(5, ge=1, le=20),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Search cached insights by semantic similarity.

    NOTE: Returns empty if no insights have been generated yet.
    Call POST /insights/generate first to seed the cache, then use this
    endpoint to retrieve previously generated insights.
    """
    insights = await embedding_service.find_similar_insights(db, query, top_k=top_k)
    return [InsightResponse.model_validate(i) for i in insights]


@router.post("/{insight_id}/upvote", response_model=InsightResponse)
async def upvote_insight(
    insight_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    insight = (await db.execute(
        select(BusinessInsight).where(BusinessInsight.id == insight_id)
    )).scalar_one_or_none()
    if not insight:
        raise HTTPException(status_code=404, detail="Insight not found")
    insight.upvotes += 1
    return InsightResponse.model_validate(insight)