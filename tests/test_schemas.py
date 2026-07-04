from datetime import datetime

import pytest
from pydantic import ValidationError

from pm_engine.schemas import (
    CostOverrunClass,
    EvidenceConfidenceMatrix,
    EvidenceConfidenceRow,
    KPIVector,
    MaturityAssessment,
    MaturityCriterion,
    MaturityDomain,
    TransformationInvariants,
)

NOW = datetime(2024, 1, 1)


def test_maturity_level_bounds():
    with pytest.raises(ValidationError):
        MaturityCriterion(domain=MaturityDomain.SOCIAL, invariant="RACI", level=6)


def test_kpi_cpi_consistency_rejected():
    with pytest.raises(ValidationError, match="CPI"):
        KPIVector(
            project_id="P01", period=NOW,
            planned_value=100.0, earned_value=80.0, actual_cost=100.0,
            cpi=1.5,  # implied EV/AC = 0.8
        )


def test_kpi_effective_indices():
    kpi = KPIVector(
        project_id="P01", period=NOW,
        planned_value=100.0, earned_value=80.0, actual_cost=100.0,
    )
    assert kpi.effective_cpi == pytest.approx(0.8)
    assert kpi.effective_spi == pytest.approx(0.8)


def test_transformation_invariant_bounds():
    with pytest.raises(ValidationError):
        TransformationInvariants(
            project_id="P01", period=NOW,
            role_confusion_index=1.2, responsibility_drift_delta=0.0,
            structural_inertia_score=0.5,
        )
    with pytest.raises(ValidationError, match="drift_delta"):
        TransformationInvariants(
            project_id="P01", period=NOW,
            role_confusion_index=0.5, responsibility_drift_delta=1.5,
            structural_inertia_score=0.5,
        )


def test_evidence_matrix_must_sum_to_one():
    with pytest.raises(ValidationError, match="sum to 1"):
        EvidenceConfidenceRow(node="D2", distribution={"1": 0.8, "0": 0.3})


def test_evidence_matrix_rejects_duplicate_nodes():
    row = EvidenceConfidenceRow(node="D2", distribution={"1": 0.8, "0": 0.2})
    with pytest.raises(ValidationError, match="duplicate"):
        EvidenceConfidenceMatrix(
            project_id="P01", generated_at=NOW, source_trace_count=1, rows=(row, row)
        )


def test_overrun_discretization_matches_thesis_states():
    assert CostOverrunClass.from_ratio(0.005) is CostOverrunClass.NEGLIGIBLE
    assert CostOverrunClass.from_ratio(0.05) is CostOverrunClass.MODERATE
    assert CostOverrunClass.from_ratio(0.5) is CostOverrunClass.SEVERE
    assert CostOverrunClass.from_ratio(1.5) is CostOverrunClass.CATASTROPHIC


def test_assessment_domain_means():
    a = MaturityAssessment(
        project_id="P01", assessed_at=NOW,
        criteria=(
            MaturityCriterion(domain=MaturityDomain.SOCIAL, invariant="RACI", level=2),
            MaturityCriterion(domain=MaturityDomain.SOCIAL, invariant="Comms plan", level=4),
        ),
    )
    assert a.domain_means[MaturityDomain.SOCIAL] == 3.0
    assert a.global_maturity == 3.0
