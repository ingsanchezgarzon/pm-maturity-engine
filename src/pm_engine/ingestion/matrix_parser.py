"""Parse qualitative maturity matrices (IB2M grids) into validated schemas.

Accepted input: a pandas DataFrame with columns
    project_id | domain | invariant | level | assessed_at
(the natural export of a spreadsheet-based maturity audit).
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from pm_engine.schemas import MaturityAssessment, MaturityCriterion, MaturityDomain

REQUIRED_COLUMNS = {"project_id", "domain", "invariant", "level", "assessed_at"}


def parse_maturity_matrix(frame: pd.DataFrame) -> list[MaturityAssessment]:
    """Validate a raw maturity grid and group it into per-project assessments."""
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"maturity matrix missing columns: {sorted(missing)}")

    assessments: list[MaturityAssessment] = []
    for (project_id, assessed_at), group in frame.groupby(["project_id", "assessed_at"]):
        criteria = tuple(
            MaturityCriterion(
                domain=MaturityDomain(str(row.domain).lower()),
                invariant=str(row.invariant),
                level=int(row.level),
            )
            for row in group.itertuples()
        )
        stamp = assessed_at if isinstance(assessed_at, datetime) else pd.Timestamp(assessed_at).to_pydatetime()
        assessments.append(
            MaturityAssessment(project_id=str(project_id), assessed_at=stamp, criteria=criteria)
        )
    return assessments
