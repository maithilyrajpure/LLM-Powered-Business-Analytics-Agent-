"""
Embedding Service
-----------------
Supports two embedding providers controlled by EMBEDDING_PROVIDER in .env:

  "local"  — sentence-transformers (all-MiniLM-L6-v2, 384 dims)
             Fully free, no API key, runs on your machine.
             First call downloads ~90 MB model, then instant.

  "openai" — OpenAI text-embedding-3-small (1536 dims)
             Paid but very cheap. Set EMBEDDING_MODEL=text-embedding-3-small
             and VECTOR_DIMENSION=1536 in .env when using this.

IMPORTANT: VECTOR_DIMENSION in .env must match your chosen model:
  all-MiniLM-L6-v2        → VECTOR_DIMENSION=384
  text-embedding-3-small  → VECTOR_DIMENSION=1536

Pipeline integration:
  1. Schema indexing  — called once on dataset upload (dataset_service)
  2. Semantic search  — called before SQL generation (analytics_agent)
  3. Insight caching  — called after successful query (analytics_agent)
  4. Insight retrieval — called before SQL generation (analytics_agent)
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.models import BusinessInsight, DataEmbedding

logger = logging.getLogger(__name__)

_SCHEMA_SEARCH_THRESHOLD = 0.55
_INSIGHT_REUSE_THRESHOLD = 0.88


class EmbeddingService:
    """Pluggable embedding backend: local sentence-transformers or OpenAI."""

    def __init__(self) -> None:
        self._openai_client = None
        self._local_model = None

    # ── Provider dispatch ──────────────────────────────────────────────────

    def _get_local_model(self):
        """Lazy-load the sentence-transformers model (downloads on first call)."""
        if self._local_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise RuntimeError(
                    "sentence-transformers is not installed. "
                    "Run: pip install sentence-transformers"
                )
            logger.info(f"[EmbeddingService] Loading local model: {settings.EMBEDDING_MODEL}")
            self._local_model = SentenceTransformer(settings.EMBEDDING_MODEL)
            logger.info("[EmbeddingService] Local model ready.")
        return self._local_model

    @property
    def _openai(self):
        """Lazy-init OpenAI client (only used when EMBEDDING_PROVIDER=openai)."""
        if self._openai_client is None:
            import openai
            if not settings.OPENAI_API_KEY:
                raise RuntimeError("OPENAI_API_KEY is required for openai embedding provider.")
            # Note: embeddings use OpenAI directly even when Groq is used for LLM,
            # because Groq does not support an embeddings API.
            self._openai_client = openai.AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        return self._openai_client

    async def embed(self, text_input: str) -> List[float]:
        """
        Generate a vector embedding for text_input.
        Routes to local sentence-transformers or OpenAI based on EMBEDDING_PROVIDER.
        """
        if settings.EMBEDDING_PROVIDER == "local":
            model = self._get_local_model()
            # SentenceTransformer.encode() is synchronous — run in a thread pool
            # to avoid blocking the async event loop
            loop = asyncio.get_event_loop()
            vector = await loop.run_in_executor(
                None,
                lambda: model.encode(text_input.strip(), show_progress_bar=False).tolist(),
            )
            return vector
        else:
            # OpenAI embeddings path
            response = await self._openai.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=text_input.strip(),
            )
            return response.data[0].embedding

    @staticmethod
    def _vec_literal(vector: List[float]) -> str:
        """Format a Python float list as the pgvector literal [x,y,...]."""
        return "[" + ",".join(str(v) for v in vector) + "]"

    # =========================================================================
    # 1. Schema indexing (called by dataset_service on upload)
    # =========================================================================

    async def index_dataset_schema(
        self,
        db: AsyncSession,
        dataset_id: UUID,
        schema_info: Dict[str, Any],
        dataset_name: str,
        description: Optional[str],
    ) -> None:
        """
        Split schema into text chunks, embed each, store in data_embeddings.
        Chunk strategy: one overview + one chunk per column.
        """
        chunks: List[tuple] = []

        col_names = ", ".join(schema_info.get("columns", []))
        overview = (
            f"Dataset: {dataset_name}\n"
            f"Description: {description or 'N/A'}\n"
            f"Columns: {col_names}\n"
            f"Approximate rows: {schema_info.get('row_count', 'unknown')}"
        )
        chunks.append(("schema_overview", overview, {}))

        for col in schema_info.get("column_details", []):
            samples = ", ".join(str(v) for v in col.get("sample_values", [])[:5])
            col_text = (
                f"Column '{col['name']}' in dataset '{dataset_name}': "
                f"type={col['dtype']}, "
                f"unique values={col.get('unique_count', 'N/A')}, "
                f"sample values: [{samples}]"
            )
            chunks.append(("column_detail", col_text, {"column": col["name"]}))

        stored = 0
        for content_type, content, meta in chunks:
            try:
                vector = await self.embed(content)
                record = DataEmbedding(
                    dataset_id=dataset_id,
                    content=content,
                    content_type=content_type,
                    embedding=vector,
                    metadata_=meta,
                )
                db.add(record)
                await db.flush()
                stored += 1
            except Exception as exc:
                logger.warning(
                    f"[EmbeddingService] Failed to store chunk '{content_type}' "
                    f"for dataset {dataset_id}: {exc}"
                )

        logger.info(
            f"[EmbeddingService] Indexed {stored}/{len(chunks)} schema "
            f"chunks for dataset {dataset_id} "
            f"(provider={settings.EMBEDDING_PROVIDER}, dim={settings.VECTOR_DIMENSION})"
        )

        # ── DEBUG: confirm embeddings are retrievable ──────────────────────
        try:
            from sqlalchemy import func as sa_func
            count_sql = text(
                "SELECT COUNT(*) FROM data_embeddings "
                "WHERE dataset_id = :dataset_id AND embedding IS NOT NULL"
            )
            count_result = await db.execute(count_sql, {"dataset_id": str(dataset_id)})
            stored_count = count_result.scalar() or 0

            sample_sql = text(
                "SELECT embedding FROM data_embeddings "
                "WHERE dataset_id = :dataset_id AND embedding IS NOT NULL LIMIT 1"
            )
            sample_result = await db.execute(sample_sql, {"dataset_id": str(dataset_id)})
            sample_row = sample_result.fetchone()
            sample_preview = (
                str(sample_row[0])[:80] + "..." if sample_row and sample_row[0] else "NONE"
            )

            logger.info(
                f"[EmbeddingService] DEBUG — embeddings_in_db={stored_count} | "
                f"sample_vector_preview={sample_preview}"
            )
            if stored_count == 0:
                logger.error(
                    "[EmbeddingService] CRITICAL: 0 embeddings stored after indexing! "
                    "Check DB flush/commit, pgvector extension, and VECTOR_DIMENSION setting."
                )
        except Exception as dbg_exc:
            logger.warning(f"[EmbeddingService] Debug count query failed (non-fatal): {dbg_exc}")

    # =========================================================================
    # 2. Semantic schema search (called by analytics_agent before SQL gen)
    # =========================================================================

    async def semantic_search_schema(
        self,
        db: AsyncSession,
        *,
        query: str,
        dataset_id: UUID,
        top_k: int = 6,
        threshold: float = _SCHEMA_SEARCH_THRESHOLD,
    ) -> List[Dict[str, Any]]:
        """
        Embed query and return top-k schema chunks above similarity threshold.
        Returns empty list (never raises) on any failure.
        """
        try:
            query_vec = await self.embed(query)
        except Exception as exc:
            logger.warning(f"[EmbeddingService] Schema search embed failed: {exc}")
            return []

        vec_str = self._vec_literal(query_vec)

        sql = text(
            f"""
            SELECT
                content,
                content_type,
                metadata,
                1 - (embedding <=> '{vec_str}'::vector) AS similarity
            FROM data_embeddings
            WHERE
                dataset_id = :dataset_id
                AND embedding IS NOT NULL
                AND 1 - (embedding <=> '{vec_str}'::vector) >= :threshold
            ORDER BY similarity DESC
            LIMIT :top_k
            """
        )
        try:
            result = await db.execute(
                sql,
                {
                    "dataset_id": str(dataset_id),
                    "threshold": threshold,
                    "top_k": top_k,
                },
            )
            rows = result.fetchall()
        except Exception as exc:
            logger.warning(f"[EmbeddingService] Schema search query failed: {exc}")
            return []

        hits = [
            {
                "content": row.content,
                "content_type": row.content_type,
                "similarity_score": round(float(row.similarity), 4),
                "metadata": row.metadata or {},
            }
            for row in rows
        ]

        logger.info(
            f"[EmbeddingService] Schema search → {len(hits)} chunk(s) "
            f"(threshold={threshold}) for dataset {dataset_id}"
        )
        return hits

    # Backward-compatible alias used by the analytics API router
    async def semantic_search_datasets(
        self,
        db: AsyncSession,
        *,
        query: str,
        dataset_id: Optional[UUID] = None,
        top_k: int = 5,
        threshold: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """
        Robust semantic search with adaptive threshold fallback.
        Never returns empty results unless the dataset has no embeddings at all.
        """
        if dataset_id is None:
            logger.warning("[SemanticSearch] No dataset_id provided — returning empty.")
            return []

        return await self._safe_semantic_search(
            db, query=query, dataset_id=dataset_id, top_k=top_k, initial_threshold=threshold
        )

    # =========================================================================
    # ADDED: Safe semantic search wrapper with adaptive threshold + fallback
    # =========================================================================

    async def _safe_semantic_search(
        self,
        db: AsyncSession,
        *,
        query: str,
        dataset_id: UUID,
        top_k: int = 5,
        initial_threshold: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """
        Wraps semantic_search_schema with:
          1. Debug logging (query, embedding sample, scores, threshold used)
          2. Adaptive threshold: tries 0.7 → 0.5 → 0.3 if no results
          3. Hard fallback: returns top_k results with NO threshold if still empty
          4. Keyword fallback: matches query words against stored content
          5. Full error isolation — never raises, always returns a list
        """
        # ── Step 1: Embed query with debug logging ─────────────────────────
        try:
            query_vec = await self.embed(query)
            logger.info(
                f"[SemanticSearch] query={query!r:.80} | "
                f"embedding_dim={len(query_vec)} | "
                f"sample={[round(v, 4) for v in query_vec[:5]]}"
            )
        except Exception as exc:
            logger.error(f"[SemanticSearch] Embedding generation failed: {exc}", exc_info=True)
            # Fall through to keyword fallback immediately
            return await self._keyword_fallback(db, query=query, dataset_id=dataset_id, top_k=top_k)

        vec_str = self._vec_literal(query_vec)

        # ── Step 2: Debug — log top-5 raw scores before any threshold ──────
        try:
            debug_sql = text(
                f"""
                SELECT content, content_type,
                       1 - (embedding <=> '{vec_str}'::vector) AS similarity
                FROM data_embeddings
                WHERE dataset_id = :dataset_id AND embedding IS NOT NULL
                ORDER BY similarity DESC
                LIMIT 5
                """
            )
            debug_rows = (await db.execute(debug_sql, {"dataset_id": str(dataset_id)})).fetchall()
            if debug_rows:
                scores = [round(float(r.similarity), 4) for r in debug_rows]
                logger.info(
                    f"[SemanticSearch] Top-5 raw similarity scores for dataset "
                    f"{dataset_id}: {scores}"
                )
            else:
                logger.warning(
                    f"[SemanticSearch] No embeddings found in data_embeddings "
                    f"for dataset_id={dataset_id}. "
                    f"Check that index_dataset_schema ran successfully on upload."
                )
                return await self._keyword_fallback(db, query=query, dataset_id=dataset_id, top_k=top_k)
        except Exception as exc:
            logger.warning(f"[SemanticSearch] Debug score query failed (non-fatal): {exc}")

        # ── Step 3: Adaptive threshold search ──────────────────────────────
        thresholds_to_try = sorted(
            {initial_threshold, 0.5, 0.3},  # deduplicate and always include fallbacks
            reverse=True,
        )
        # Only try thresholds at or below the requested one
        thresholds_to_try = [t for t in thresholds_to_try if t <= initial_threshold + 0.01]

        for threshold in thresholds_to_try:
            try:
                hits = await self.semantic_search_schema(
                    db,
                    query=query,
                    dataset_id=dataset_id,
                    top_k=top_k,
                    threshold=threshold,
                )
                if hits:
                    logger.info(
                        f"[SemanticSearch] {len(hits)} result(s) found at "
                        f"threshold={threshold} (initial={initial_threshold}) | "
                        f"fallback_triggered={threshold < initial_threshold}"
                    )
                    return hits
                logger.info(
                    f"[SemanticSearch] 0 results at threshold={threshold}, "
                    f"{'trying lower threshold' if threshold > 0.3 else 'proceeding to no-threshold fallback'}"
                )
            except Exception as exc:
                logger.warning(f"[SemanticSearch] Query at threshold={threshold} failed: {exc}")

        # ── Step 4: Hard fallback — return top_k WITHOUT any threshold ──────
        logger.warning(
            f"[SemanticSearch] All threshold attempts exhausted. "
            f"Activating no-threshold fallback (top_{top_k}) for dataset={dataset_id}"
        )
        try:
            fallback_sql = text(
                f"""
                SELECT content, content_type, metadata,
                       1 - (embedding <=> '{vec_str}'::vector) AS similarity
                FROM data_embeddings
                WHERE dataset_id = :dataset_id AND embedding IS NOT NULL
                ORDER BY similarity DESC
                LIMIT :top_k
                """
            )
            result = await db.execute(fallback_sql, {"dataset_id": str(dataset_id), "top_k": top_k})
            rows = result.fetchall()
            if rows:
                hits = [
                    {
                        "content": row.content,
                        "content_type": row.content_type,
                        "similarity_score": round(float(row.similarity), 4),
                        "metadata": row.metadata or {},
                    }
                    for row in rows
                ]
                logger.info(
                    f"[SemanticSearch] No-threshold fallback returned {len(hits)} result(s) "
                    f"(top score={hits[0]['similarity_score']} if hits else 'n/a')"
                )
                return hits
        except Exception as exc:
            logger.error(f"[SemanticSearch] No-threshold fallback failed: {exc}", exc_info=True)

        # ── Step 5: Keyword fallback ────────────────────────────────────────
        logger.warning("[SemanticSearch] All vector approaches failed. Trying keyword fallback.")
        return await self._keyword_fallback(db, query=query, dataset_id=dataset_id, top_k=top_k)

    async def _keyword_fallback(
        self,
        db: AsyncSession,
        *,
        query: str,
        dataset_id: UUID,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Last-resort: match query words against stored content via ILIKE.
        Returns a best-effort list; never raises.
        """
        words = [w.strip() for w in query.split() if len(w.strip()) > 2]
        if not words:
            return []

        conditions = " OR ".join(f"content ILIKE :w{i}" for i in range(len(words)))
        params: Dict[str, Any] = {"dataset_id": str(dataset_id), "top_k": top_k}
        for i, w in enumerate(words):
            params[f"w{i}"] = f"%{w}%"

        try:
            kw_sql = text(
                f"""
                SELECT content, content_type, metadata
                FROM data_embeddings
                WHERE dataset_id = :dataset_id AND ({conditions})
                LIMIT :top_k
                """
            )
            result = await db.execute(kw_sql, params)
            rows = result.fetchall()
            hits = [
                {
                    "content": row.content,
                    "content_type": row.content_type,
                    "similarity_score": 0.0,   # no vector score available
                    "metadata": row.metadata or {},
                }
                for row in rows
            ]
            if hits:
                logger.info(f"[SemanticSearch] Keyword fallback returned {len(hits)} result(s)")
            else:
                logger.warning(
                    "[SemanticSearch] Keyword fallback also returned 0 results. "
                    "Dataset may have no embeddings — re-upload to trigger re-indexing."
                )
            return hits
        except Exception as exc:
            logger.error(f"[SemanticSearch] Keyword fallback query failed: {exc}", exc_info=True)
            return []

    # =========================================================================
    # 3. Insight caching (called by analytics_agent after successful query)
    # =========================================================================

    async def cache_insight(
        self,
        db: AsyncSession,
        *,
        dataset_id: UUID,
        source_query_id: UUID,
        title: str,
        insight_text: str,
    ) -> Optional[BusinessInsight]:
        """Embed and persist a BusinessInsight row. Returns None on failure."""
        combined = f"{title}\n{insight_text}"
        try:
            vector = await self.embed(combined)
        except Exception as exc:
            logger.warning(f"[EmbeddingService] Failed to embed insight: {exc}")
            return None

        insight = BusinessInsight(
            title=title[:500],
            insight_text=insight_text,
            embedding=vector,
            source_query_id=source_query_id,
            dataset_id=dataset_id,
        )
        db.add(insight)
        try:
            await db.flush()
            logger.info(f"[EmbeddingService] Cached insight {insight.id}")
            return insight
        except Exception as exc:
            logger.warning(f"[EmbeddingService] Failed to flush cached insight: {exc}")
            return None

    # =========================================================================
    # 4. Insight retrieval (called by analytics_agent before SQL gen)
    # =========================================================================

    async def find_similar_insight(
        self,
        db: AsyncSession,
        *,
        query: str,
        dataset_id: UUID,
        threshold: float = _INSIGHT_REUSE_THRESHOLD,
    ) -> Optional[BusinessInsight]:
        """
        Return the most similar cached insight if score >= threshold, else None.
        High threshold (0.88) ensures we only reuse truly matching insights.
        """
        try:
            query_vec = await self.embed(query)
        except Exception as exc:
            logger.warning(f"[EmbeddingService] Insight search embed failed: {exc}")
            return None

        vec_str = self._vec_literal(query_vec)

        sql = text(
            f"""
            SELECT id, 1 - (embedding <=> '{vec_str}'::vector) AS similarity
            FROM business_insights
            WHERE
                dataset_id = :dataset_id
                AND embedding IS NOT NULL
                AND 1 - (embedding <=> '{vec_str}'::vector) >= :threshold
            ORDER BY similarity DESC
            LIMIT 1
            """
        )
        try:
            result = await db.execute(
                sql,
                {
                    "dataset_id": str(dataset_id),
                    "threshold": threshold,
                },
            )
            row = result.fetchone()
        except Exception as exc:
            logger.warning(f"[EmbeddingService] Insight similarity query failed: {exc}")
            return None

        if row is None:
            return None

        insight = (
            await db.execute(
                select(BusinessInsight).where(BusinessInsight.id == row.id)
            )
        ).scalar_one_or_none()

        if insight:
            logger.info(
                f"[EmbeddingService] Reusing cached insight {insight.id} "
                f"(similarity={row.similarity:.4f})"
            )
        return insight

    # Backward-compatible plural alias used by the insights API router
    async def find_similar_insights(
        self,
        db: AsyncSession,
        query: str,
        *,
        top_k: int = 5,
    ) -> List[BusinessInsight]:
        """Return up to top_k cached insights similar to query, with adaptive fallback."""
        try:
            query_vec = await self.embed(query)
        except Exception as exc:
            logger.warning(f"[EmbeddingService] Could not embed query: {exc}")
            return []

        vec_str = self._vec_literal(query_vec)

        logger.info(
            f"[InsightSearch] query={query!r:.80} | "
            f"embedding_dim={len(query_vec)} | "
            f"sample={[round(v, 4) for v in query_vec[:5]]}"
        )

        # Adaptive threshold: 0.70 → 0.50 → 0.30 → no-threshold fallback
        for threshold in (0.70, 0.50, 0.30):
            try:
                sql = text(
                    f"""
                    SELECT id, 1 - (embedding <=> '{vec_str}'::vector) AS similarity
                    FROM business_insights
                    WHERE embedding IS NOT NULL
                    AND 1 - (embedding <=> '{vec_str}'::vector) >= :threshold
                    ORDER BY similarity DESC
                    LIMIT :top_k
                    """
                )
                result = await db.execute(sql, {"threshold": threshold, "top_k": top_k})
                ids = [row.id for row in result.fetchall()]
                if ids:
                    logger.info(
                        f"[InsightSearch] {len(ids)} insight(s) at threshold={threshold}"
                    )
                    res = await db.execute(
                        select(BusinessInsight).where(BusinessInsight.id.in_(ids))
                    )
                    return list(res.scalars().all())
                logger.info(f"[InsightSearch] 0 results at threshold={threshold}")
            except Exception as exc:
                logger.warning(f"[InsightSearch] Query at threshold={threshold} failed: {exc}")

        # Hard fallback — return top_k with no threshold applied
        logger.warning(
            "[InsightSearch] All thresholds exhausted. "
            "Returning top results without threshold (fallback)."
        )
        try:
            fallback_sql = text(
                f"""
                SELECT id, 1 - (embedding <=> '{vec_str}'::vector) AS similarity
                FROM business_insights
                WHERE embedding IS NOT NULL
                ORDER BY similarity DESC
                LIMIT :top_k
                """
            )
            result = await db.execute(fallback_sql, {"top_k": top_k})
            ids = [row.id for row in result.fetchall()]
            if not ids:
                # No insights cached at all yet — return empty gracefully
                logger.info("[InsightSearch] No cached insights in DB yet.")
                return []
            res = await db.execute(
                select(BusinessInsight).where(BusinessInsight.id.in_(ids))
            )
            insights = list(res.scalars().all())
            logger.info(f"[InsightSearch] No-threshold fallback returned {len(insights)} insight(s)")
            return insights
        except Exception as exc:
            logger.error(f"[InsightSearch] Fallback query failed: {exc}", exc_info=True)
            return []


embedding_service = EmbeddingService()