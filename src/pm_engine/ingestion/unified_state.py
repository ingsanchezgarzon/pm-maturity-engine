"""Assemble heterogeneous artifacts into UnifiedProjectState snapshots and
flatten them into the tabular feature frame consumed by all four ML engines.
"""

from __future__ import annotations

import pandas as pd

from pm_engine.schemas import (
    CostOutcome,
    DriftFactor,
    KPITimeseries,
    MaturityAssessment,
    MaturityDomain,
    TraceEvent,
    TransformationInvariants,
    UnifiedProjectState,
)


def assemble_states(
    assessments: list[MaturityAssessment],
    kpi_series: list[KPITimeseries] | None = None,
    traces: list[TraceEvent] | None = None,
    transformations: list[TransformationInvariants] | None = None,
    drift_observations: dict[str, dict[DriftFactor, bool]] | None = None,
    outcomes: list[CostOutcome] | None = None,
) -> list[UnifiedProjectState]:
    kpi_by_project = {s.project_id: s for s in (kpi_series or [])}
    tf_by_project = {t.project_id: t for t in (transformations or [])}
    outcome_by_project = {o.project_id: o for o in (outcomes or [])}
    traces_by_project: dict[str, list[TraceEvent]] = {}
    for t in traces or []:
        traces_by_project.setdefault(t.project_id, []).append(t)

    states: list[UnifiedProjectState] = []
    for a in assessments:
        states.append(
            UnifiedProjectState(
                project_id=a.project_id,
                snapshot_at=a.assessed_at,
                maturity=a,
                kpis=kpi_by_project.get(a.project_id),
                traces=tuple(traces_by_project.get(a.project_id, [])),
                transformation=tf_by_project.get(a.project_id),
                drift_observations=(drift_observations or {}).get(a.project_id, {}),
                outcome=outcome_by_project.get(a.project_id),
            )
        )
    return states


def states_to_frame(states: list[UnifiedProjectState]) -> pd.DataFrame:
    """Flatten unified states to the numeric feature table.

    Columns: maturity_<domain> (mean 1-5), maturity_global, cpi, spi,
    rci / drift_delta / inertia (transformation invariants),
    D1..D12 (0/1 observed drifts), overrun_ratio + overrun_class (target).
    """
    rows: list[dict] = []
    for s in states:
        row: dict = {"project_id": s.project_id, "snapshot_at": s.snapshot_at}
        means = s.maturity.domain_means
        for domain in MaturityDomain:
            row[f"maturity_{domain.value}"] = means.get(domain, float("nan"))
        row["maturity_global"] = s.maturity.global_maturity
        if s.kpis:
            last = s.kpis.points[-1]
            row["cpi"] = last.effective_cpi
            row["spi"] = last.effective_spi
        else:
            row["cpi"] = row["spi"] = float("nan")
        if s.transformation:
            row["rci"] = s.transformation.role_confusion_index
            row["drift_delta"] = s.transformation.responsibility_drift_delta
            row["inertia"] = s.transformation.structural_inertia_score
        else:
            row["rci"] = row["drift_delta"] = row["inertia"] = float("nan")
        for d in DriftFactor:
            row[d.value] = int(s.drift_observations.get(d, False)) if s.drift_observations else float("nan")
        if s.outcome:
            row["overrun_ratio"] = s.outcome.overrun_ratio
            row["overrun_class"] = s.outcome.overrun_class.value
        else:
            row["overrun_ratio"] = float("nan")
            row["overrun_class"] = None
        rows.append(row)
    return pd.DataFrame(rows)
