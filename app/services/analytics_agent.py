"""
Analytics Agent Service
-----------------------
Orchestrates the NLP -> SQL -> Execute -> Insight -> Chart pipeline,
now augmented with vector-embedding steps at the start and end.

Enriched pipeline (new steps marked with [NEW]):
------------------------------------------------
  1. [NEW] Insight cache lookup — if a very similar question was answered
           before, return the cached insight immediately (zero LLM + SQL cost).
  2. Create a PROCESSING AnalyticsQuery record.
  3. Load dataset schema (SchemaService).
  4. [NEW] Semantic schema search — embed the question, retrieve the most
           relevant column-description chunks from pgvector, and append them
           to the schema block that goes into the SQL-generation prompt.
  5. NL -> SQL (NLPToSQLService) — now with enriched schema context.
  6. Execute SQL (SQLExecutionService).
  7. Generate business insight (InsightService).
  8. Build chart config (ChartService, optional).
  9. [NEW] Cache insight — store the new insight + its embedding so future
           similar questions can skip to step 1.
 10. Persist and return the AnalyticsQuery record.

Everything is contained inside this file.  No other file is modified.
"""

from __future__ import annotations

import logging
import time
from typing import Optional
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.models import AnalyticsQuery, QueryStatus
from app.services.schema_service import schema_service
from app.services.nlp_to_sql_service import nlp_to_sql_service
from app.services.sql_execution_service import sql_execution_service
from app.services.insight_service import insight_service
from app.services.chart_service import chart_service
from app.services.embedding_service import embedding_service

logger = logging.getLogger(__name__)

# ── Tuning knobs (override via config if needed) ───────────────────────────────
# Number of schema chunks injected into the SQL prompt.
_SCHEMA_CONTEXT_TOP_K: int = 6
# Cosine-similarity floor for schema chunk retrieval.
_SCHEMA_CONTEXT_THRESHOLD: float = 0.55
# Cosine-similarity floor for insight cache reuse (higher = stricter).
_INSIGHT_CACHE_THRESHOLD: float = 0.88


class AnalyticsAgentService:
    """Orchestrates the end-to-end NL -> SQL -> result pipeline."""

    # =========================================================================
    # Public: core pipeline
    # =========================================================================

    async def process_analytics_query(
        self,
        db: AsyncSession,
        *,
        user_id: UUID,
        dataset_id: UUID,
        question: str,
        include_chart: bool = True,
    ) -> AnalyticsQuery:
        """
        Full pipeline with semantic-embedding integration.

        Returns an AnalyticsQuery record whose status is either COMPLETED or
        FAILED.  The caller should inspect ``record.status`` and
        ``record.error_message`` when status is FAILED.
        """
        wall_start = time.monotonic()

        # ------------------------------------------------------------------
        # Step 1 [NEW] — Insight cache lookup
        # ------------------------------------------------------------------
        # Before touching the LLM or the database table, check whether we
        # already have a cached insight for a semantically identical question.
        # If found, wrap it in a synthetic COMPLETED record and return early.
        # ------------------------------------------------------------------
        cached = await self._try_cached_insight(db, question=question, dataset_id=dataset_id)
        if cached is not None:
            # Build a lightweight synthetic record — no SQL was run.
            synthetic = AnalyticsQuery(
                user_id=user_id,
                dataset_id=dataset_id,
                natural_language_query=question,
                status=QueryStatus.COMPLETED,
                generated_sql="-- served from insight cache",
                insight_text=cached.insight_text,
                query_result=None,
                chart_config=None,
                execution_time_ms=round((time.monotonic() - wall_start) * 1000, 2),
            )
            db.add(synthetic)
            await db.flush()
            logger.info(
                f"[AnalyticsAgent] Cache hit — returned insight {cached.id} "
                f"for question={question!r:.60}"
            )
            return synthetic

        # ------------------------------------------------------------------
        # Step 2 — Create PROCESSING record
        # ------------------------------------------------------------------
        record = AnalyticsQuery(
            user_id=user_id,
            dataset_id=dataset_id,
            natural_language_query=question,
            status=QueryStatus.PROCESSING,
        )
        db.add(record)
        await db.flush()

        try:
            # --------------------------------------------------------------
            # Step 3 — Load dataset schema
            # --------------------------------------------------------------
            schema_ctx = await schema_service.get_dataset_schema_context(
                db, dataset_id=dataset_id, owner_id=user_id
            )
            if schema_ctx is None:
                raise ValueError(
                    f"Dataset {dataset_id} not found or not owned by this user."
                )

            allowed_columns = [c["name"] for c in schema_ctx["column_details"]]
            table_name = schema_ctx["table_name"]

            # --------------------------------------------------------------
            # Step 4 [NEW] — Semantic schema search
            # Embed the user question and retrieve the most relevant column-
            # description chunks.  Append them to the schema block so the LLM
            # has fine-grained, question-specific context when writing SQL.
            # --------------------------------------------------------------
            enriched_schema_block = await self._build_enriched_schema_block(
                db,
                question=question,
                dataset_id=dataset_id,
                base_schema_block=schema_ctx["llm_prompt_block"],
            )

            # --------------------------------------------------------------
            # Step 5 — NL -> SQL (with enriched schema context)
            # --------------------------------------------------------------
            generated_sql = await nlp_to_sql_service.generate_sql(
                question=question,
                schema_block=enriched_schema_block,   # <-- enriched here
            )
            record.generated_sql = generated_sql

            # --------------------------------------------------------------
            # Step 6 — Execute SQL
            # --------------------------------------------------------------
            exec_result = await sql_execution_service.execute_select(
                db,
                sql=generated_sql,
                allowed_columns=allowed_columns,
                table_name=table_name,
            )

            # --------------------------------------------------------------
            # Step 7 — Generate business insight
            # --------------------------------------------------------------
            insight_text = await insight_service.generate_insight(
                question=question,
                exec_result=exec_result,
            )

            # --------------------------------------------------------------
            # Step 8 — Build chart config (optional, non-blocking)
            # --------------------------------------------------------------
            chart = None
            if include_chart:
                chart = chart_service.build_chart_from_result(
                    exec_result,
                    question=question,
                )

            # --------------------------------------------------------------
            # Step 9 [NEW] — Cache the new insight
            # Run fire-and-forget; failure must never break the response.
            # --------------------------------------------------------------
            if insight_text:
                await self._cache_new_insight(
                    db,
                    dataset_id=dataset_id,
                    source_query_id=record.id,
                    question=question,
                    insight_text=insight_text,
                )

            # --------------------------------------------------------------
            # Step 10 — Persist result
            # --------------------------------------------------------------
            record.query_result = exec_result
            record.insight_text = insight_text
            record.chart_config = chart
            record.status = QueryStatus.COMPLETED
            record.execution_time_ms = round(
                (time.monotonic() - wall_start) * 1000, 2
            )

            logger.info(
                f"[AnalyticsAgent] query={record.id} "
                f"rows={exec_result['row_count']} "
                f"ms={record.execution_time_ms} "
                f"insight={'yes' if insight_text else 'none'} "
                f"chart={chart['chart_type'] if chart else 'none'}"
            )

        except Exception as exc:
            logger.error(
                f"[AnalyticsAgent] query={record.id} failed: {exc}",
                exc_info=True,
            )
            # Rollback the broken transaction before trying to write anything
            await db.rollback()

            # Re-add the record in a fresh transaction state
            record.status = QueryStatus.FAILED
            record.error_message = str(exc)
            record.execution_time_ms = round(
                (time.monotonic() - wall_start) * 1000, 2
            )
            db.add(record)

        await db.flush()
        return record

    # =========================================================================
    # Public: chat interface (thin wrapper; unchanged externally)
    # =========================================================================

    async def chat_with_data(
        self,
        db: AsyncSession,
        *,
        user_id: UUID,
        dataset_id: UUID,
        message: str,
        history: list,
        session_id: str,
    ) -> dict:
        """
        Conversational interface — single-turn NL->SQL query wrapped in a
        chat-shaped response.  Benefits from the full embedding pipeline
        (cache lookup + enriched schema) automatically via process_analytics_query.
        """
        try:
            record = await self.process_analytics_query(
                db,
                user_id=user_id,
                dataset_id=dataset_id,
                question=message,
                include_chart=False,
            )

            if record.status == QueryStatus.FAILED:
                return {
                    "session_id": session_id,
                    "message": f"Sorry, I couldn't answer that: {record.error_message}",
                    "sql_used": record.generated_sql,
                    "data_summary": None,
                    "chart_config": None,
                    "follow_up_questions": [],
                    "tokens_used": 0,
                }

            result = record.query_result or {}
            row_count = result.get("row_count", 0)
            truncated = result.get("truncated", False)
            from_cache = record.generated_sql == "-- served from insight cache"

            if from_cache:
                summary_msg = record.insight_text or "Here is the cached insight."
            else:
                summary_msg = (
                    record.insight_text
                    or (
                        f"Found {row_count} row(s)"
                        + (" (result truncated to 1 000 rows)" if truncated else "")
                        + "."
                    )
                )

            return {
                "session_id": session_id,
                "message": summary_msg,
                "sql_used": record.generated_sql,
                "data_summary": result if not from_cache else None,
                "chart_config": None,
                "follow_up_questions": [],
                "tokens_used": 0,
            }

        except Exception as exc:
            logger.error(f"[Chat] session={session_id}: {exc}", exc_info=True)
            return {
                "session_id": session_id,
                "message": f"An unexpected error occurred: {exc}",
                "sql_used": None,
                "data_summary": None,
                "chart_config": None,
                "follow_up_questions": [],
                "tokens_used": 0,
            }

    # =========================================================================
    # Private helpers
    # =========================================================================

    async def _try_cached_insight(
        self,
        db: AsyncSession,
        *,
        question: str,
        dataset_id: UUID,
    ) -> Optional[object]:
        """
        Return a BusinessInsight if one is cached with similarity >=
        _INSIGHT_CACHE_THRESHOLD, otherwise None.

        Failures are swallowed so the main pipeline is never blocked.
        """
        try:
            return await embedding_service.find_similar_insight(
                db,
                query=question,
                dataset_id=dataset_id,
                threshold=_INSIGHT_CACHE_THRESHOLD,
            )
        except Exception as exc:
            logger.warning(
                f"[AnalyticsAgent] Insight cache lookup failed (non-fatal): {exc}"
            )
            return None

    async def _build_enriched_schema_block(
        self,
        db: AsyncSession,
        *,
        question: str,
        dataset_id: UUID,
        base_schema_block: str,
    ) -> str:
        """
        Append semantically-relevant column context chunks to the base schema
        block that will be injected into the SQL-generation system prompt.

        If semantic search returns nothing (e.g., embeddings not yet indexed,
        or OpenAI unavailable), the original base_schema_block is returned
        unchanged so the pipeline continues normally.
        """
        try:
            hits = await embedding_service.semantic_search_schema(
                db,
                query=question,
                dataset_id=dataset_id,
                top_k=_SCHEMA_CONTEXT_TOP_K,
                threshold=_SCHEMA_CONTEXT_THRESHOLD,
            )
        except Exception as exc:
            logger.warning(
                f"[AnalyticsAgent] Schema search failed (non-fatal): {exc}"
            )
            return base_schema_block

        if not hits:
            logger.debug(
                "[AnalyticsAgent] No schema context chunks retrieved — "
                "using base schema block only."
            )
            return base_schema_block

        # Deduplicate (same content_type+content can appear once)
        seen: set = set()
        unique_hits = []
        for h in hits:
            key = h["content"]
            if key not in seen:
                seen.add(key)
                unique_hits.append(h)

        context_lines = [
            "\n\nSEMANTIC CONTEXT (most relevant columns for this question):",
            "The following column descriptions were retrieved because they are",
            "semantically similar to the user's question. Prioritise these columns.",
        ]
        for i, h in enumerate(unique_hits, 1):
            score = h["similarity_score"]
            context_lines.append(
                f"  [{i}] (similarity={score:.2f}) {h['content']}"
            )

        enriched = base_schema_block + "\n".join(context_lines)

        logger.info(
            f"[AnalyticsAgent] Injected {len(unique_hits)} semantic context "
            f"chunk(s) into SQL prompt for dataset {dataset_id}"
        )
        return enriched

    async def _cache_new_insight(
        self,
        db: AsyncSession,
        *,
        dataset_id: UUID,
        source_query_id: UUID,
        question: str,
        insight_text: str,
    ) -> None:
        """
        Persist the newly generated insight with its embedding.
        Failures are swallowed — caching is a best-effort optimisation.
        """
        try:
            await embedding_service.cache_insight(
                db,
                dataset_id=dataset_id,
                source_query_id=source_query_id,
                title=question,
                insight_text=insight_text,
            )
        except Exception as exc:
            logger.warning(
                f"[AnalyticsAgent] Insight caching failed (non-fatal): {exc}"
            )


analytics_agent = AnalyticsAgentService()
