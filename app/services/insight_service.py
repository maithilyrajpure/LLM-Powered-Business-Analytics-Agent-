"""
Insight Generation Service
--------------------------
Generates a short, business-friendly 2-3 sentence insight from an SQL query
result using an OpenAI-compatible Chat Completions API.

Works with:
  - Groq  (free): set LLM_BASE_URL=https://api.groq.com/openai/v1
  - OpenAI (paid): leave LLM_BASE_URL empty
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import openai

from app.core.config import settings

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a senior business analyst who specialises in turning raw query results
into clear, actionable observations for non-technical stakeholders.

Rules you MUST follow:
1. Write exactly 2-3 sentences. No more, no less.
2. Focus on the most meaningful trend, outlier, or key number in the data.
3. Use plain business language — avoid SQL jargon, column names as-is, or
   technical implementation details.
4. If the result set is empty or contains no meaningful data, say so briefly.
5. Do NOT start with "The data shows" or "Based on the query". Be direct.
6. Output only the insight text — no preamble, no markdown, no bullet points.
"""

_USER_TEMPLATE = """\
The user asked: "{question}"

The SQL query returned the following result:
{result_summary}

Write a 2-3 sentence business insight based on this result.
"""


def _summarise_result(exec_result: Dict[str, Any], max_rows: int = 20) -> str:
    columns: list = exec_result.get("columns", [])
    rows: list = exec_result.get("rows", [])
    row_count: int = exec_result.get("row_count", len(rows))
    truncated: bool = exec_result.get("truncated", False)

    if not columns and not rows:
        return "The query returned no data."

    sample = rows[:max_rows]
    header = " | ".join(columns)
    divider = "-" * len(header)
    body_lines = [" | ".join(str(v) for v in row) for row in sample]
    summary_parts = [header, divider] + body_lines

    if row_count > max_rows or truncated:
        summary_parts.append(f"... ({row_count} total rows — showing first {len(sample)})")
    else:
        summary_parts.append(f"Total rows: {row_count}")

    return "\n".join(summary_parts)


class InsightService:
    """Generates a short business insight from a query result via LLM."""

    def __init__(self) -> None:
        self._client: Optional[openai.AsyncOpenAI] = None

    @property
    def client(self) -> openai.AsyncOpenAI:
        if self._client is None:
            self._client = openai.AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                base_url=settings.LLM_BASE_URL if settings.LLM_BASE_URL else None,
            )
        return self._client

    async def generate_insight(
        self,
        *,
        question: str,
        exec_result: Dict[str, Any],
    ) -> Optional[str]:
        """
        Generate a 2-3 sentence business insight for the given query result.
        Returns None if generation fails — pipeline is never blocked.
        """
        result_summary = _summarise_result(exec_result)
        user_prompt = _USER_TEMPLATE.format(
            question=question,
            result_summary=result_summary,
        )

        try:
            response = await self.client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=200,
            )

            insight = (response.choices[0].message.content or "").strip()

            logger.info(
                f"[InsightService] model={settings.OPENAI_MODEL} "
                f"tokens={response.usage.total_tokens if response.usage else '?'} "
                f"insight_preview={insight[:80]!r}"
            )

            return insight if insight else None

        except openai.OpenAIError as exc:
            logger.warning(f"[InsightService] LLM API error — insight skipped: {exc}")
            return None
        except Exception as exc:
            logger.error(f"[InsightService] Unexpected error — insight skipped: {exc}", exc_info=True)
            return None


insight_service = InsightService()
