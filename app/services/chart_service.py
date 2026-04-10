"""
Chart Service
-------------
Converts a raw SQL exec_result into a Plotly-compatible JSON chart config.

Design decisions
----------------
* Pure sync — no async needed; all work is in-memory pandas/Plotly.
* Auto-detects chart type from column dtypes and cardinality:
    - 1 numeric col only            → single-value KPI card (indicator)
    - 1 categorical + 1 numeric     → bar chart
    - 1 datetime/date + 1 numeric   → line chart
    - 2 numeric cols                → scatter plot
    - 1 categorical + ≥2 numerics   → grouped bar chart
    - >2 columns, mixed types       → table (fallback)
* Returns a dict that is directly JSON-serialisable (no Plotly Figure objects
  leave this module) — safe to store in the JSON column on AnalyticsQuery.
* On any failure returns None so the rest of the pipeline is never blocked.
* build_auto_dashboard() and compute_kpi_metrics() on DashboardService are
  updated here to replace the NotImplementedError stubs.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Plotly colour palette (accessible, business-friendly) ──────────────────
_PALETTE = [
    "#4F81BD", "#C0504D", "#9BBB59", "#8064A2",
    "#4BACC6", "#F79646", "#2C4770", "#772C2C",
]

_PLOTLY_LAYOUT_DEFAULTS: Dict[str, Any] = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"family": "Inter, sans-serif", "size": 13, "color": "#374151"},
    "margin": {"l": 48, "r": 24, "t": 40, "b": 48},
    "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    "colorway": _PALETTE,
}


# ── Helpers ────────────────────────────────────────────────────────────────

def _exec_result_to_df(exec_result: Dict[str, Any]) -> pd.DataFrame:
    """Convert the exec_result dict returned by SQLExecutionService to a DataFrame."""
    columns: List[str] = exec_result.get("columns", [])
    rows: List[List[Any]] = exec_result.get("rows", [])
    if not columns or not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=columns)
    # Attempt dtype inference
    df = df.infer_objects()
    for col in df.select_dtypes(include="object").columns:
        try:
            df[col] = pd.to_datetime(df[col], infer_datetime_format=True)
        except (ValueError, TypeError):
            pass
    return df


def _is_datetime(series: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(series)


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _layout(title: str, xaxis_title: str = "", yaxis_title: str = "") -> Dict[str, Any]:
    base = dict(_PLOTLY_LAYOUT_DEFAULTS)
    base["title"] = {"text": title, "font": {"size": 15, "color": "#111827"}}
    if xaxis_title:
        base["xaxis"] = {"title": xaxis_title}
    if yaxis_title:
        base["yaxis"] = {"title": yaxis_title}
    return base


# ── Chart builders ─────────────────────────────────────────────────────────

def _bar_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> Dict[str, Any]:
    return {
        "chart_type": "bar",
        "data": [
            {
                "type": "bar",
                "x": df[x_col].astype(str).tolist(),
                "y": df[y_col].tolist(),
                "name": y_col,
                "marker": {"color": _PALETTE[0]},
            }
        ],
        "layout": _layout(title, xaxis_title=x_col, yaxis_title=y_col),
    }


def _grouped_bar_chart(
    df: pd.DataFrame, cat_col: str, num_cols: List[str], title: str
) -> Dict[str, Any]:
    traces = [
        {
            "type": "bar",
            "x": df[cat_col].astype(str).tolist(),
            "y": df[nc].tolist(),
            "name": nc,
            "marker": {"color": _PALETTE[i % len(_PALETTE)]},
        }
        for i, nc in enumerate(num_cols)
    ]
    layout = _layout(title, xaxis_title=cat_col)
    layout["barmode"] = "group"
    return {"chart_type": "grouped_bar", "data": traces, "layout": layout}


def _line_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> Dict[str, Any]:
    x_vals = df[x_col]
    # Convert timestamps to ISO strings so they are JSON-serialisable
    if _is_datetime(x_vals):
        x_vals = x_vals.dt.strftime("%Y-%m-%d")
    return {
        "chart_type": "line",
        "data": [
            {
                "type": "scatter",
                "mode": "lines+markers",
                "x": x_vals.tolist(),
                "y": df[y_col].tolist(),
                "name": y_col,
                "line": {"color": _PALETTE[0], "width": 2},
            }
        ],
        "layout": _layout(title, xaxis_title=x_col, yaxis_title=y_col),
    }


def _scatter_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str) -> Dict[str, Any]:
    return {
        "chart_type": "scatter",
        "data": [
            {
                "type": "scatter",
                "mode": "markers",
                "x": df[x_col].tolist(),
                "y": df[y_col].tolist(),
                "marker": {"color": _PALETTE[0], "size": 8, "opacity": 0.7},
                "name": f"{x_col} vs {y_col}",
            }
        ],
        "layout": _layout(title, xaxis_title=x_col, yaxis_title=y_col),
    }


def _indicator_chart(df: pd.DataFrame, value_col: str, title: str) -> Dict[str, Any]:
    value = df[value_col].iloc[0] if len(df) == 1 else df[value_col].sum()
    return {
        "chart_type": "indicator",
        "data": [
            {
                "type": "indicator",
                "mode": "number",
                "value": round(float(value), 4) if value is not None else 0,
                "title": {"text": value_col},
            }
        ],
        "layout": _layout(title),
    }


def _table_chart(df: pd.DataFrame, title: str) -> Dict[str, Any]:
    """Fallback: render data as a Plotly table."""
    return {
        "chart_type": "table",
        "data": [
            {
                "type": "table",
                "header": {
                    "values": df.columns.tolist(),
                    "fill": {"color": "#4F81BD"},
                    "font": {"color": "white", "size": 12},
                    "align": "left",
                },
                "cells": {
                    "values": [df[c].astype(str).tolist() for c in df.columns],
                    "fill": {"color": ["#F9FAFB", "#FFFFFF"]},
                    "align": "left",
                },
            }
        ],
        "layout": _layout(title),
    }


# ── Auto-detection logic ───────────────────────────────────────────────────

class ChartService:
    """Builds a JSON-serialisable Plotly chart config from an exec_result dict."""

    def build_chart_from_result(
        self,
        exec_result: Dict[str, Any],
        question: str = "",
    ) -> Optional[Dict[str, Any]]:
        """
        Entry point.  Returns a Plotly-compatible dict or None on failure.

        Parameters
        ----------
        exec_result:
            Dict with keys ``columns``, ``rows``, ``row_count``, ``truncated``
            — exactly what SQLExecutionService.execute_select returns.
        question:
            Original NL question, used as the chart title fallback.
        """
        try:
            df = _exec_result_to_df(exec_result)
            if df.empty:
                logger.info("[ChartService] Empty result — no chart generated.")
                return None

            title = question.rstrip("?").strip().capitalize() or "Query result"
            return self._auto_detect_and_build(df, title)

        except Exception as exc:
            logger.warning(f"[ChartService] Chart generation failed — skipped: {exc}", exc_info=True)
            return None

    # ── build_auto_dashboard & compute_kpi_metrics (replaces DashboardService stubs) ──

    def build_auto_dashboard(
        self, df: pd.DataFrame, dataset_name: str
    ) -> List[Dict[str, Any]]:
        """
        Generate a list of Plotly chart configs for a full dataset overview.
        Called by the /dashboard/{id} endpoint via DashboardService.
        """
        charts: List[Dict[str, Any]] = []
        if df.empty:
            return charts

        num_cols = [c for c in df.columns if _is_numeric(df[c])]
        dt_cols = [c for c in df.columns if _is_datetime(df[c])]
        cat_cols = [
            c for c in df.columns
            if not _is_numeric(df[c]) and not _is_datetime(df[c])
            and df[c].nunique() <= 30
        ]

        # Time-series line charts
        if dt_cols and num_cols:
            x = dt_cols[0]
            agg = df.groupby(x)[num_cols[:3]].sum().reset_index().sort_values(x)
            for nc in num_cols[:3]:
                charts.append(_line_chart(agg, x, nc, f"{nc} over time — {dataset_name}"))

        # Bar charts for categorical × numeric
        if cat_cols and num_cols:
            x = cat_cols[0]
            y = num_cols[0]
            agg = df.groupby(x)[y].sum().reset_index().sort_values(y, ascending=False).head(15)
            charts.append(_bar_chart(agg, x, y, f"Top {x} by {y} — {dataset_name}"))

        # Scatter for two numeric cols
        if len(num_cols) >= 2:
            charts.append(_scatter_chart(df.head(500), num_cols[0], num_cols[1],
                                         f"{num_cols[0]} vs {num_cols[1]} — {dataset_name}"))

        return charts

    def compute_kpi_metrics(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Compute summary KPI metrics for numeric columns."""
        numeric = df.select_dtypes(include="number")
        return [
            {
                "label": col,
                "value": round(float(numeric[col].sum()), 2),
                "change": None,
                "change_direction": "neutral",
                "unit": None,
            }
            for col in numeric.columns
        ]

    # ── Internal auto-detection ────────────────────────────────────────────

    def _auto_detect_and_build(self, df: pd.DataFrame, title: str) -> Dict[str, Any]:
        cols = df.columns.tolist()
        num_cols = [c for c in cols if _is_numeric(df[c])]
        dt_cols = [c for c in cols if _is_datetime(df[c])]
        cat_cols = [c for c in cols if c not in num_cols and c not in dt_cols]

        logger.debug(
            f"[ChartService] cols={cols} num={num_cols} dt={dt_cols} cat={cat_cols}"
        )

        # ── Single numeric column → indicator ─────────────────────────────
        if len(cols) == 1 and num_cols:
            return _indicator_chart(df, num_cols[0], title)

        # ── Datetime + numeric → line chart ───────────────────────────────
        if dt_cols and num_cols:
            df_sorted = df.sort_values(dt_cols[0])
            return _line_chart(df_sorted, dt_cols[0], num_cols[0], title)

        # ── Categorical + multiple numerics → grouped bar ──────────────────
        if cat_cols and len(num_cols) >= 2:
            top = df.sort_values(num_cols[0], ascending=False).head(20)
            return _grouped_bar_chart(top, cat_cols[0], num_cols[:4], title)

        # ── Categorical + single numeric → bar chart ──────────────────────
        if cat_cols and len(num_cols) == 1:
            top = df.sort_values(num_cols[0], ascending=False).head(20)
            return _bar_chart(top, cat_cols[0], num_cols[0], title)

        # ── Two numeric cols → scatter ─────────────────────────────────────
        if len(num_cols) >= 2:
            return _scatter_chart(df.head(500), num_cols[0], num_cols[1], title)

        # ── Single numeric, multiple rows → bar with row index ─────────────
        if num_cols:
            idx_col = cat_cols[0] if cat_cols else cols[0]
            return _bar_chart(df.head(30), idx_col, num_cols[0], title)

        # ── Fallback: table ────────────────────────────────────────────────
        return _table_chart(df.head(50), title)


chart_service = ChartService()
