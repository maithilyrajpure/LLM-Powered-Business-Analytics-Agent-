"""
NLP → SQL Service
-----------------
Converts a natural language question into a PostgreSQL SELECT query
using an OpenAI-compatible Chat Completions API.

Works with:
  - Groq  (free): set LLM_BASE_URL=https://api.groq.com/openai/v1, model=llama-3.3-70b-versatile
  - OpenAI (paid): leave LLM_BASE_URL empty, model=gpt-4o
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import openai

from app.core.config import settings

logger = logging.getLogger(__name__)

_SYSTEM_TEMPLATE = """\
You are an expert PostgreSQL analyst.

Your ONLY job is to write a single, correct, read-only PostgreSQL SELECT query
that answers the user's question.

Rules you MUST follow:
1. Output ONLY the raw SQL — no markdown fences, no explanation, no prose.
2. Use ONLY the table name and column names shown in the schema below.
   Do NOT invent or guess column names.
3. Always quote identifiers with double quotes: "column_name".
4. Use only SELECT statements. Never INSERT, UPDATE, DELETE, DROP, etc.
5. If the question cannot be answered with the available columns, output
   exactly: CANNOT_ANSWER
6. Keep the query efficient: avoid SELECT * when specific columns suffice.
7. For aggregations, always include a GROUP BY clause where needed.
8. Prefer readable aliases (e.g. AS total_revenue).

DATABASE SCHEMA:
{schema_block}
"""

_USER_TEMPLATE = "Question: {question}"


class NLPToSQLService:
    """Translates a natural-language question into a PostgreSQL SELECT query."""

    def __init__(self) -> None:
        self._client: Optional[openai.AsyncOpenAI] = None

    @property
    def client(self) -> openai.AsyncOpenAI:
        if self._client is None:
            if not settings.OPENAI_API_KEY:
                raise RuntimeError(
                    "OPENAI_API_KEY is not configured. "
                    "For Groq: set it to your Groq API key from console.groq.com"
                )
            self._client = openai.AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                # base_url=None uses the default OpenAI endpoint
                # base_url="https://api.groq.com/openai/v1" routes to Groq
                base_url=settings.LLM_BASE_URL if settings.LLM_BASE_URL else None,
            )
        return self._client

    async def generate_sql(
        self,
        question: str,
        schema_block: str,
    ) -> str:
        """
        Returns a raw SQL string, or raises ValueError if generation fails
        or if the model signals CANNOT_ANSWER.
        """
        system_prompt = _SYSTEM_TEMPLATE.format(schema_block=schema_block)
        user_prompt = _USER_TEMPLATE.format(question=question)

        for attempt in range(1, 3):  # up to 2 attempts
            try:
                response = await self.client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=800,
                )
                raw = response.choices[0].message.content or ""
                sql = self._extract_sql(raw)

                logger.info(
                    f"[NLPToSQL] attempt={attempt} "
                    f"model={settings.OPENAI_MODEL} "
                    f"tokens={response.usage.total_tokens if response.usage else '?'} "
                    f"sql_preview={sql[:80]!r}"
                )

                if sql.upper() == "CANNOT_ANSWER":
                    raise ValueError(
                        "The question cannot be answered with the available dataset columns. "
                        "Please rephrase or check which columns are available."
                    )

                return sql

            except openai.OpenAIError as exc:
                logger.warning(f"[NLPToSQL] OpenAI/Groq error on attempt {attempt}: {exc}")
                if attempt == 2:
                    raise ValueError(f"LLM API error: {exc}") from exc

        raise ValueError("SQL generation failed after retries.")

    @staticmethod
    def _extract_sql(raw: str) -> str:
        """Strip markdown fences and whitespace from the model output."""
        cleaned = re.sub(r"```(?:sql)?", "", raw, flags=re.IGNORECASE)
        cleaned = cleaned.strip("`").strip()
        cleaned = cleaned.rstrip(";").strip()
        return cleaned


nlp_to_sql_service = NLPToSQLService()
