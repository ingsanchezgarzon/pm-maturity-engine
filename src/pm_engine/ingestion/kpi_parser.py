"""Parse continuous quantitative EVM/KPI timeseries into validated schemas."""

from __future__ import annotations

import pandas as pd

from pm_engine.schemas import KPITimeseries, KPIVector

REQUIRED_COLUMNS = {"project_id", "period", "planned_value", "earned_value", "actual_cost"}


def parse_kpi_frame(frame: pd.DataFrame) -> list[KPITimeseries]:
    """Validate a raw KPI export and group it into per-project timeseries."""
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"KPI frame missing columns: {sorted(missing)}")

    series: list[KPITimeseries] = []
    for project_id, group in frame.groupby("project_id"):
        group = group.sort_values("period")
        points = tuple(
            KPIVector(
                project_id=str(project_id),
                period=pd.Timestamp(row.period).to_pydatetime(),
                planned_value=float(row.planned_value),
                earned_value=float(row.earned_value),
                actual_cost=float(row.actual_cost),
                cpi=float(row.cpi) if "cpi" in frame.columns and pd.notna(row.cpi) else None,
                spi=float(row.spi) if "spi" in frame.columns and pd.notna(row.spi) else None,
            )
            for row in group.itertuples()
        )
        series.append(KPITimeseries(project_id=str(project_id), points=points))
    return series
