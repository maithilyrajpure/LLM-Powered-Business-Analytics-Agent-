"""
Tests for the NLP -> SQL -> Execute pipeline.

Run with:
    pytest tests/test_analytics_pipeline.py -v

These tests use mocks so no live DB or OpenAI key is required.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4


# ─── SchemaService ────────────────────────────────────────────────────────────

class TestSchemaService:
    def test_build_llm_prompt_block(self):
        from app.services.schema_service import SchemaService

        svc = SchemaService()
        block = svc._build_llm_prompt_block(
            table_name="ds_abc123_sales",
            dataset_name="Sales Data",
            description="Monthly sales by product",
            columns=[
                {"name": "product", "pg_type": "TEXT", "sample_values": ["A", "B"]},
                {"name": "revenue", "pg_type": "DOUBLE PRECISION", "sample_values": [100, 200]},
            ],
            row_count=5000,
        )
        assert 'TABLE NAME: "ds_abc123_sales"' in block
        assert "DATASET: Sales Data" in block
        assert "product | TEXT" in block
        assert "revenue | DOUBLE PRECISION" in block
        assert "5,000" in block

    def test_pandas_to_pg_mapping(self):
        from app.services.schema_service import SchemaService

        assert SchemaService._pandas_to_pg("int64") == "BIGINT"
        assert SchemaService._pandas_to_pg("float64") == "DOUBLE PRECISION"
        assert SchemaService._pandas_to_pg("object") == "TEXT"
        assert SchemaService._pandas_to_pg("unknown_dtype") == "TEXT"


# ─── NLPToSQLService ──────────────────────────────────────────────────────────

class TestNLPToSQLService:
    def test_extract_sql_strips_fences(self):
        from app.services.nlp_to_sql_service import NLPToSQLService

        svc = NLPToSQLService()
        raw = '```sql\nSELECT "product", SUM("revenue") FROM "t" GROUP BY "product";\n```'
        result = svc._extract_sql(raw)
        assert result.startswith("SELECT")
        assert "```" not in result
        assert not result.endswith(";")

    def test_extract_sql_no_fences(self):
        from app.services.nlp_to_sql_service import NLPToSQLService

        svc = NLPToSQLService()
        raw = 'SELECT "id" FROM "ds_abc_sales"'
        assert svc._extract_sql(raw) == raw

    @pytest.mark.asyncio
    async def test_generate_sql_cannot_answer(self):
        from app.services.nlp_to_sql_service import NLPToSQLService

        svc = NLPToSQLService()
        mock_choice = MagicMock()
        mock_choice.message.content = "CANNOT_ANSWER"
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = None

        with patch.object(svc, "client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            with pytest.raises(ValueError, match="cannot be answered"):
                await svc.generate_sql(
                    question="What is the weather tomorrow?",
                    schema_block="TABLE NAME: ds_abc_sales\n...",
                )

    @pytest.mark.asyncio
    async def test_generate_sql_returns_clean_sql(self):
        from app.services.nlp_to_sql_service import NLPToSQLService

        svc = NLPToSQLService()
        mock_choice = MagicMock()
        mock_choice.message.content = (
            '```sql\nSELECT "product", SUM("revenue") AS total_revenue\n'
            'FROM "ds_abc_sales"\nGROUP BY "product"\nORDER BY total_revenue DESC\nLIMIT 5;\n```'
        )
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = MagicMock(total_tokens=120)

        with patch.object(svc, "client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            sql = await svc.generate_sql(
                question="Top 5 products by revenue",
                schema_block="TABLE NAME: ds_abc_sales\n...",
            )

        assert sql.startswith("SELECT")
        assert "```" not in sql
        assert not sql.endswith(";")


# ─── SQLExecutionService ──────────────────────────────────────────────────────

class TestSQLExecutionService:
    def test_clean_sql_strips_fences_and_semicolon(self):
        from app.services.sql_execution_service import SQLExecutionService

        svc = SQLExecutionService()
        assert svc._clean_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
        assert svc._clean_sql("SELECT 1;") == "SELECT 1"

    def test_assert_select_only_blocks_dml(self):
        from app.services.sql_execution_service import SQLExecutionService

        svc = SQLExecutionService()
        with pytest.raises(ValueError, match="Only SELECT"):
            svc._assert_select_only("INSERT INTO t VALUES (1)")
        with pytest.raises(ValueError, match="Only SELECT"):
            svc._assert_select_only("UPDATE t SET x=1")

    def test_assert_select_only_allows_with(self):
        from app.services.sql_execution_service import SQLExecutionService

        svc = SQLExecutionService()
        svc._assert_select_only("WITH cte AS (SELECT 1) SELECT * FROM cte")

    def test_forbidden_keywords(self):
        from app.services.sql_execution_service import SQLExecutionService

        svc = SQLExecutionService()
        with pytest.raises(ValueError, match="Forbidden SQL keyword"):
            svc._assert_no_forbidden_keywords("SELECT 1; DROP TABLE users")
        with pytest.raises(ValueError, match="Forbidden SQL keyword"):
            svc._assert_no_forbidden_keywords("SELECT 1; DELETE FROM t")

    def test_already_has_limit(self):
        from app.services.sql_execution_service import SQLExecutionService

        svc = SQLExecutionService()
        assert svc._already_has_limit("SELECT * FROM t LIMIT 100") is True
        assert svc._already_has_limit("SELECT * FROM t") is False

    def test_serialise_types(self):
        from app.services.sql_execution_service import SQLExecutionService
        from decimal import Decimal
        from datetime import datetime, date
        from uuid import UUID

        svc = SQLExecutionService()
        assert svc._serialise(Decimal("3.14")) == 3.14
        dt = datetime(2024, 1, 15, 12, 0, 0)
        assert svc._serialise(dt) == "2024-01-15T12:00:00"
        assert svc._serialise(date(2024, 1, 15)) == "2024-01-15"
        uid = UUID("12345678-1234-5678-1234-567812345678")
        assert svc._serialise(uid) == "12345678-1234-5678-1234-567812345678"
        assert svc._serialise(42) == 42

    @pytest.mark.asyncio
    async def test_execute_select_rejects_non_select(self):
        from app.services.sql_execution_service import SQLExecutionService

        svc = SQLExecutionService()
        mock_db = AsyncMock()
        with pytest.raises(ValueError):
            await svc.execute_select(
                mock_db,
                sql="DROP TABLE users",
                allowed_columns=["id"],
                table_name="users",
            )

    @pytest.mark.asyncio
    async def test_execute_select_success(self):
        from app.services.sql_execution_service import SQLExecutionService

        svc = SQLExecutionService()
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [("widget", 500), ("gadget", 300)]
        mock_result.keys.return_value = ["product", "total_revenue"]

        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await svc.execute_select(
            mock_db,
            sql='SELECT "product", SUM("revenue") AS total_revenue FROM "ds_abc" GROUP BY "product"',
            allowed_columns=["product", "revenue"],
            table_name="ds_abc",
        )

        assert result["columns"] == ["product", "total_revenue"]
        assert result["row_count"] == 2
        assert result["truncated"] is False
        assert result["rows"][0] == ["widget", 500]


# ─── Integration: full pipeline (all external calls mocked) ──────────────────

class TestAnalyticsPipeline:
    @pytest.mark.asyncio
    async def test_process_analytics_query_success(self):
        from app.services.analytics_agent import AnalyticsAgentService
        from app.models.models import QueryStatus

        agent = AnalyticsAgentService()
        user_id = uuid4()
        dataset_id = uuid4()

        schema_ctx = {
            "table_name": "ds_abc_sales",
            "dataset_name": "Sales",
            "column_details": [
                {"name": "product", "pg_type": "TEXT", "sample_values": ["A"]},
                {"name": "revenue", "pg_type": "DOUBLE PRECISION", "sample_values": [100]},
            ],
            "row_count": 1000,
            "llm_prompt_block": 'TABLE NAME: "ds_abc_sales"\nCOLUMNS:\n  - product | TEXT\n  - revenue | DOUBLE PRECISION',
        }

        fake_sql = 'SELECT "product", SUM("revenue") AS total FROM "ds_abc_sales" GROUP BY "product"'
        fake_result = {
            "columns": ["product", "total"],
            "rows": [["widget", 5000]],
            "row_count": 1,
            "truncated": False,
            "execution_ms": 12.5,
        }

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()

        with (
            patch("app.services.analytics_agent.embedding_service") as mock_embed,
            patch("app.services.analytics_agent.schema_service") as mock_schema,
            patch("app.services.analytics_agent.nlp_to_sql_service") as mock_nlp,
            patch("app.services.analytics_agent.sql_execution_service") as mock_exec,
            patch("app.services.analytics_agent.insight_service") as mock_insight,
            patch("app.services.analytics_agent.chart_service") as mock_chart,
        ):
            # Embedding: no cache hit, empty schema search results
            mock_embed.find_similar_insight = AsyncMock(return_value=None)
            mock_embed.semantic_search_schema = AsyncMock(return_value=[])
            mock_embed.cache_insight = AsyncMock(return_value=None)

            mock_schema.get_dataset_schema_context = AsyncMock(return_value=schema_ctx)
            mock_nlp.generate_sql = AsyncMock(return_value=fake_sql)
            mock_exec.execute_select = AsyncMock(return_value=fake_result)
            mock_insight.generate_insight = AsyncMock(return_value="Widget leads with $5,000 in revenue.")
            mock_chart.build_chart_from_result = MagicMock(return_value={"chart_type": "bar"})

            record = await agent.process_analytics_query(
                mock_db,
                user_id=user_id,
                dataset_id=dataset_id,
                question="Top products by revenue",
            )

        assert record.status == QueryStatus.COMPLETED
        assert record.generated_sql == fake_sql
        assert record.query_result == fake_result
        assert record.insight_text == "Widget leads with $5,000 in revenue."
        assert record.error_message is None

    @pytest.mark.asyncio
    async def test_process_analytics_query_cache_hit(self):
        """When embedding_service finds a cached insight, return it without SQL."""
        from app.services.analytics_agent import AnalyticsAgentService
        from app.models.models import QueryStatus, BusinessInsight

        agent = AnalyticsAgentService()
        user_id = uuid4()
        dataset_id = uuid4()

        cached_insight = MagicMock(spec=BusinessInsight)
        cached_insight.id = uuid4()
        cached_insight.insight_text = "Cached: Widget leads with $5,000 in revenue."

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()

        with patch("app.services.analytics_agent.embedding_service") as mock_embed:
            mock_embed.find_similar_insight = AsyncMock(return_value=cached_insight)

            record = await agent.process_analytics_query(
                mock_db,
                user_id=user_id,
                dataset_id=dataset_id,
                question="Top products by revenue",
            )

        assert record.status == QueryStatus.COMPLETED
        assert record.generated_sql == "-- served from insight cache"
        assert record.insight_text == cached_insight.insight_text

    @pytest.mark.asyncio
    async def test_process_analytics_query_dataset_not_found(self):
        from app.services.analytics_agent import AnalyticsAgentService
        from app.models.models import QueryStatus

        agent = AnalyticsAgentService()
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()

        with (
            patch("app.services.analytics_agent.embedding_service") as mock_embed,
            patch("app.services.analytics_agent.schema_service") as mock_schema,
        ):
            mock_embed.find_similar_insight = AsyncMock(return_value=None)
            mock_schema.get_dataset_schema_context = AsyncMock(return_value=None)

            record = await agent.process_analytics_query(
                mock_db,
                user_id=uuid4(),
                dataset_id=uuid4(),
                question="Any question",
            )

        assert record.status == QueryStatus.FAILED
        assert "not found" in record.error_message.lower()

    @pytest.mark.asyncio
    async def test_chat_with_data_returns_insight(self):
        from app.services.analytics_agent import AnalyticsAgentService
        from app.models.models import QueryStatus

        agent = AnalyticsAgentService()
        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()

        with (
            patch("app.services.analytics_agent.embedding_service") as mock_embed,
            patch("app.services.analytics_agent.schema_service") as mock_schema,
            patch("app.services.analytics_agent.nlp_to_sql_service") as mock_nlp,
            patch("app.services.analytics_agent.sql_execution_service") as mock_exec,
            patch("app.services.analytics_agent.insight_service") as mock_insight,
            patch("app.services.analytics_agent.chart_service") as mock_chart,
        ):
            mock_embed.find_similar_insight = AsyncMock(return_value=None)
            mock_embed.semantic_search_schema = AsyncMock(return_value=[])
            mock_embed.cache_insight = AsyncMock(return_value=None)
            mock_schema.get_dataset_schema_context = AsyncMock(return_value={
                "table_name": "ds_t",
                "dataset_name": "T",
                "column_details": [{"name": "revenue", "pg_type": "DOUBLE PRECISION", "sample_values": []}],
                "row_count": 100,
                "llm_prompt_block": "TABLE NAME: ds_t",
            })
            mock_nlp.generate_sql = AsyncMock(return_value='SELECT SUM("revenue") FROM "ds_t"')
            mock_exec.execute_select = AsyncMock(return_value={
                "columns": ["sum"], "rows": [[99000]], "row_count": 1,
                "truncated": False, "execution_ms": 5.0,
            })
            mock_insight.generate_insight = AsyncMock(return_value="Total revenue is $99,000.")
            mock_chart.build_chart_from_result = MagicMock(return_value=None)

            result = await agent.chat_with_data(
                mock_db,
                user_id=uuid4(),
                dataset_id=uuid4(),
                message="What is total revenue?",
                history=[],
                session_id="test-session-1",
            )

        assert result["session_id"] == "test-session-1"
        assert "99,000" in result["message"]
        assert result["sql_used"] is not None
