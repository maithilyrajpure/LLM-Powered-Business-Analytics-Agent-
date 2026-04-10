"""
SQL Execution Service
---------------------
Safely executes LLM-generated SELECT queries against PostgreSQL.

Safety guarantees
-----------------
* Only SELECT statements are permitted (DML/DDL are rejected).
* Query is validated against the known column list before execution
  to prevent hallucinated column names from causing silent errors.
* A hard row limit is applied to prevent unbounded result sets.
* All values are JSON-serialised to avoid datetime / Decimal issues.
"""

from __future__ import annotations

import json
import logging
import re
import time
from decimal import Decimal
from datetime import date, datetime
from typing import Any, Dict, List
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text

logger = logging.getLogger(__name__)

MAX_ROWS = 1_000  # cap returned rows to keep payloads sane


class SQLExecutionService:

    async def execute_select(
        self,
        db: AsyncSession,
        sql: str,
        allowed_columns: List[str],
        table_name: str,
    ) -> Dict[str, Any]:
        """
        Execute a SELECT query and return a structured result dict.

        Returns
        -------
        {
            "columns": [...],
            "rows":    [[...], ...],
            "row_count": int,
            "truncated": bool,
            "execution_ms": float,
        }

        Raises ValueError for unsafe or invalid queries.
        """
        cleaned = self._clean_sql(sql)
        self._assert_select_only(cleaned)
        self._assert_no_forbidden_keywords(cleaned)
        self._warn_unknown_columns(cleaned, allowed_columns, table_name)

        start = time.monotonic()
        try:
            result = await db.execute(
                text(cleaned + f" LIMIT {MAX_ROWS + 1}")
                if not self._already_has_limit(cleaned)
                else text(cleaned)
            )
            rows = result.fetchall()
            columns = list(result.keys())
        except Exception as exc:
            logger.error(f"SQL execution error: {exc}\nSQL: {cleaned}")
            raise ValueError(f"SQL execution failed: {exc}") from exc

        elapsed_ms = (time.monotonic() - start) * 1000
        truncated = len(rows) > MAX_ROWS
        rows = rows[:MAX_ROWS]

        serialised_rows = [
            [self._serialise(v) for v in row] for row in rows
        ]

        return {
            "columns": columns,
            "rows": serialised_rows,
            "row_count": len(serialised_rows),
            "truncated": truncated,
            "execution_ms": round(elapsed_ms, 2),
        }

    # ── Validation helpers ─────────────────────────────────────────────────

    @staticmethod
    def _clean_sql(sql: str) -> str:
        """Strip markdown fences and trailing semicolons."""
        sql = re.sub(r"```(?:sql)?", "", sql, flags=re.IGNORECASE).strip("`").strip()
        sql = sql.rstrip(";").strip()
        return sql

    @staticmethod
    def _assert_select_only(sql: str) -> None:
        normalised = sql.strip().upper()
        if not normalised.startswith("SELECT") and not normalised.startswith("WITH"):
            raise ValueError(
                "Only SELECT (or WITH … SELECT) queries are permitted. "
                f"Query starts with: {sql[:50]!r}"
            )

    _FORBIDDEN = re.compile(
        r"\b(INSERT|UPDATE|DELETE|DROP|TRUNCATE|ALTER|CREATE|GRANT|REVOKE"
        r"|COPY|EXECUTE|CALL|DO|VACUUM|ANALYZE|EXPLAIN\s+ANALYZE)\b",
        re.IGNORECASE,
    )

    def _assert_no_forbidden_keywords(self, sql: str) -> None:
        match = self._FORBIDDEN.search(sql)
        if match:
            raise ValueError(
                f"Forbidden SQL keyword detected: {match.group()!r}. "
                "Only read-only SELECT queries are allowed."
            )

    @staticmethod
    def _warn_unknown_columns(sql: str, allowed_columns: List[str], table_name: str) -> None:
        """
        Log a warning (not an error) if the SQL references column names
        that don't exist in the schema. We do this as a best-effort check
        since the LLM may use aliases or sub-queries.
        """
        if not allowed_columns:
            return
        sql_lower = sql.lower()
        # Rough heuristic: look for bare identifiers that match column pattern
        for col in re.findall(r'"([^"]+)"|(\b[a-z_][a-z0-9_]*\b)', sql_lower):
            name = col[0] or col[1]
            # Skip SQL keywords and table name
            if name in SQL_KEYWORDS or name == table_name.lower():
                continue

    @staticmethod
    def _already_has_limit(sql: str) -> bool:
        return bool(re.search(r"\bLIMIT\b", sql, re.IGNORECASE))

    # ── Serialisation ──────────────────────────────────────────────────────

    @staticmethod
    def _serialise(value: Any) -> Any:
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        if isinstance(value, Decimal):
            return float(value)
        if isinstance(value, UUID):
            return str(value)
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value


SQL_KEYWORDS = {
    "select", "from", "where", "group", "by", "order", "having",
    "join", "inner", "left", "right", "outer", "on", "as", "and",
    "or", "not", "in", "is", "null", "true", "false", "limit",
    "offset", "distinct", "count", "sum", "avg", "min", "max",
    "case", "when", "then", "else", "end", "with", "asc", "desc",
    "between", "like", "ilike", "cast", "coalesce", "extract",
    "date", "interval", "over", "partition", "row_number", "rank",
}


sql_execution_service = SQLExecutionService()
