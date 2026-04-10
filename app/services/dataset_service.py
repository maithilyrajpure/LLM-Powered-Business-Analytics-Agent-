"""
Dataset Service
---------------
Handles CSV upload, schema extraction, dynamic table creation in PostgreSQL,
and embedding indexing.
"""

from __future__ import annotations

import io
import logging
from typing import Any, Dict, Optional
from uuid import UUID

import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text

from app.core.database import engine
from app.models.models import Dataset
from app.services.embedding_service import embedding_service

logger = logging.getLogger(__name__)

# Map pandas dtypes → PostgreSQL column types
DTYPE_MAP = {
    "int64": "BIGINT",
    "int32": "INTEGER",
    "float64": "DOUBLE PRECISION",
    "float32": "REAL",
    "bool": "BOOLEAN",
    "object": "TEXT",
    "datetime64[ns]": "TIMESTAMP",
}


class DatasetService:

    # ── Upload & ingest ────────────────────────────────────────────────────

    async def ingest_csv(
        self,
        db: AsyncSession,
        file_bytes: bytes,
        filename: str,
        dataset_name: str,
        description: Optional[str],
        owner_id: UUID,
    ) -> Dataset:
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1")
        df.columns = [self._safe_col(c) for c in df.columns]

        schema_info = self._extract_schema(df)
        table_name = f"ds_{owner_id.hex[:8]}_{self._safe_table(dataset_name)}"

        # Create dynamic table and bulk-insert data
        await self._create_and_load_table(table_name, df)

        dataset = Dataset(
            name=dataset_name,
            description=description,
            schema_info={**schema_info, "table_name": table_name},
            row_count=len(df),
            table_name=table_name,
            owner_id=owner_id,
        )
        db.add(dataset)
        await db.flush()

        # Index schema for semantic search
        await embedding_service.index_dataset_schema(
            db, dataset.id, schema_info, dataset_name, description
        )

        logger.info(f"Ingested dataset '{dataset_name}' → table '{table_name}' ({len(df)} rows)")
        return dataset

    async def _create_and_load_table(self, table_name: str, df: pd.DataFrame) -> None:
        col_defs = ", ".join(
            f'"{col}" {DTYPE_MAP.get(str(df[col].dtype), "TEXT")}'
            for col in df.columns
        )
        async with engine.begin() as conn:
            await conn.execute(text(f'DROP TABLE IF EXISTS "{table_name}"'))
            await conn.execute(text(f'CREATE TABLE "{table_name}" ({col_defs})'))

        # Bulk insert via sync SQLAlchemy (fastest path)
        from sqlalchemy import create_engine as sync_engine_factory
        from app.core.config import settings

        sync_engine = sync_engine_factory(settings.DATABASE_URL_SYNC)
        df.to_sql(table_name, sync_engine, if_exists="append", index=False, method="multi", chunksize=1000)
        sync_engine.dispose()

    # ── Schema extraction ──────────────────────────────────────────────────

    def _extract_schema(self, df: pd.DataFrame) -> Dict[str, Any]:
        column_details = []
        for col in df.columns:
            series = df[col]
            column_details.append({
                "name": col,
                "dtype": str(series.dtype),
                "null_count": int(series.isna().sum()),
                "unique_count": int(series.nunique()),
                "sample_values": series.dropna().head(5).tolist(),
            })

        schema: Dict[str, Any] = {
            "columns": df.columns.tolist(),
            "row_count": len(df),
            "column_details": column_details,
        }

        num_cols = df.select_dtypes(include="number")
        if not num_cols.empty:
            schema["numeric_summary"] = num_cols.describe().to_dict()

        return schema

    # ── Retrieval ──────────────────────────────────────────────────────────

    async def get_dataset(
        self, db: AsyncSession, dataset_id: UUID, owner_id: UUID
    ) -> Optional[Dataset]:
        stmt = select(Dataset).where(
            Dataset.id == dataset_id, Dataset.owner_id == owner_id, Dataset.is_active == True
        )
        return (await db.execute(stmt)).scalar_one_or_none()

    async def list_datasets(
        self, db: AsyncSession, owner_id: UUID
    ) -> list[Dataset]:
        stmt = (
            select(Dataset)
            .where(Dataset.owner_id == owner_id, Dataset.is_active == True)
            .order_by(Dataset.created_at.desc())
        )
        return list((await db.execute(stmt)).scalars().all())

    async def preview_data(
        self, db: AsyncSession, dataset_id: UUID, owner_id: UUID, limit: int = 50
    ) -> Dict[str, Any]:
        dataset = await self.get_dataset(db, dataset_id, owner_id)
        if not dataset:
            raise ValueError("Dataset not found")
        result = await db.execute(text(f'SELECT * FROM "{dataset.table_name}" LIMIT {limit}'))
        rows = result.fetchall()
        cols = list(result.keys())
        return {
            "columns": cols,
            "rows": [dict(zip(cols, r)) for r in rows],
            "total_rows": dataset.row_count,
        }

    async def delete_dataset(
        self, db: AsyncSession, dataset_id: UUID, owner_id: UUID
    ) -> bool:
        dataset = await self.get_dataset(db, dataset_id, owner_id)
        if not dataset:
            return False
        dataset.is_active = False
        try:
            async with engine.begin() as conn:
                await conn.execute(text(f'DROP TABLE IF EXISTS "{dataset.table_name}"'))
        except Exception as exc:
            logger.warning(f"Could not drop table {dataset.table_name}: {exc}")
        return True

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _safe_col(name: str) -> str:
        import re
        return re.sub(r"[^a-zA-Z0-9_]", "_", name.strip().lower())

    @staticmethod
    def _safe_table(name: str) -> str:
        import re
        return re.sub(r"[^a-z0-9]", "_", name.strip().lower())[:40]


dataset_service = DatasetService()
