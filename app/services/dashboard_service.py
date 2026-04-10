"""
Dashboard Service
-----------------
Delegates chart building and KPI computation to ChartService.
The stubs that previously raised NotImplementedError are now wired up.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


class DashboardService:
    """Thin wrapper — delegates to ChartService to avoid circular imports."""

    def build_chart(self, chart_config: Dict[str, Any]) -> Dict[str, Any]:
        """Pass-through: the config is already built; return it as-is."""
        return chart_config

    def build_auto_dashboard(self, df: pd.DataFrame, dataset_name: str) -> List[Dict[str, Any]]:
        from app.services.chart_service import chart_service  # lazy import avoids circular dep
        return chart_service.build_auto_dashboard(df, dataset_name)

    def compute_kpi_metrics(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        from app.services.chart_service import chart_service
        return chart_service.compute_kpi_metrics(df)


dashboard_service = DashboardService()
