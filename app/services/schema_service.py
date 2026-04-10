"""
Schema Service
--------------
Builds a rich, LLM-readable schema context from a Dataset record.
Used by the analytics service to ground SQL generation.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text

from app.models.models import Dataset

logger = logging.getLogger(__name__)


class SchemaService:
    """Extracts and formats database schema info for LLM context."""

    async def get_dataset_schema_context(
        self,
        db: AsyncSession,
        dataset_id: UUID,
        owner_id: UUID,
    ) -> Optional[Dict[str, Any]]:
        """
        Return a dict with:
          - table_name      : the actual Postgres table
          - column_details  : list of {name, dtype, pg_type, sample_values}
          - row_count       : int
          - llm_prompt_block: a pre-formatted string ready to embed in an LLM prompt
        Returns None if dataset not found.
        """
        dataset = (
            await db.execute(
                select(Dataset).where(
                    Dataset.id == dataset_id,
                    Dataset.owner_id == owner_id,
                    Dataset.is_active == True,
                )
            )
        ).scalar_one_or_none()

        if not dataset:
            return None

        schema_info: Dict[str, Any] = dataset.schema_info or {}
        column_details: List[Dict[str, Any]] = schema_info.get("column_details", [])

        # Augment with live Postgres column types if available
        live_types = await self._fetch_live_column_types(db, dataset.table_name)

        enriched_columns: List[Dict[str, Any]] = []
        for col in column_details:
            pg_type = live_types.get(col["name"], self._pandas_to_pg(col.get("dtype", "object")))
            enriched_columns.append(
                {
                    "name": col["name"],
                    "dtype": col.get("dtype", "object"),
                    "pg_type": pg_type,
                    "sample_values": col.get("sample_values", []),
                    "null_count": col.get("null_count", 0),
                    "unique_count": col.get("unique_count", 0),
                }
            )

        llm_block = self._build_llm_prompt_block(
            table_name=dataset.table_name,
            dataset_name=dataset.name,
            description=dataset.description,
            columns=enriched_columns,
            row_count=dataset.row_count,
        )

        return {
            "table_name": dataset.table_name,
            "dataset_name": dataset.name,
            "column_details": enriched_columns,
            "row_count": dataset.row_count,
            "llm_prompt_block": llm_block,
        }

    # ── Internal helpers ───────────────────────────────────────────────────

    async def _fetch_live_column_types(
        self, db: AsyncSession, table_name: str
    ) -> Dict[str, str]:
        """Query information_schema for real Postgres column types."""
        try:
            result = await db.execute(
                text(
                    """
                    SELECT column_name, data_type
                    FROM information_schema.columns
                    WHERE table_name = :table_name
                    ORDER BY ordinal_position
                    """
                ),
                {"table_name": table_name},
            )
            return {row[0]: row[1].upper() for row in result.fetchall()}
        except Exception as exc:
            logger.warning(f"Could not fetch live column types for {table_name}: {exc}")
            return {}

    @staticmethod
    def _pandas_to_pg(dtype: str) -> str:
        mapping = {
            "int64": "BIGINT",
            "int32": "INTEGER",
            "float64": "DOUBLE PRECISION",
            "float32": "REAL",
            "bool": "BOOLEAN",
            "object": "TEXT",
            "datetime64[ns]": "TIMESTAMP",
        }
        return mapping.get(dtype, "TEXT")

    @staticmethod
    def _build_llm_prompt_block(
        *,
        table_name: str,
        dataset_name: str,
        description: Optional[str],
        columns: List[Dict[str, Any]],
        row_count: int,
    ) -> str:
        """Build the schema block that gets injected into the LLM system prompt."""
        lines = [
            f"TABLE NAME: \"{table_name}\"",
            f"DATASET: {dataset_name}",
        ]
        if description:
            lines.append(f"DESCRIPTION: {description}")
        lines.append(f"APPROXIMATE ROW COUNT: {row_count:,}")
        lines.append("")
        lines.append("COLUMNS (name | postgres_type | sample_values):")
        for col in columns:
            samples = ", ".join(str(v) for v in col["sample_values"][:5])
            lines.append(f"  - {col['name']} | {col['pg_type']} | [{samples}]")

        return "\n".join(lines)


schema_service = SchemaService()
