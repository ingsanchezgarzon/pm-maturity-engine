import pytest
from causalnex.structure import StructureModel

from pm_engine.models.causal import (
    CausalInferenceService,
    CausalNetworkBuilder,
    edge_agreement,
    expert_structure,
    learn_structure,
)
from pm_engine.models.causal.network import validate_structure_rules
from pm_engine.synthetic_data import generate


@pytest.fixture(scope="module")
def dataset():
    return generate(n_projects=8, n_months=24, seed=7)


@pytest.fixture(scope="module")
def service(dataset):
    builder = CausalNetworkBuilder(expert_structure()).fit(dataset.frame)
    return CausalInferenceService(builder)


def test_expert_structure_is_valid_dag():
    sm = expert_structure()
    validate_structure_rules(sm)  # raises on violation


def test_max_parents_rule_enforced():
    sm = expert_structure()
    # Give technical_drift a 6th parent (it already has D3,D5,D6,D7,D9).
    sm.add_edge("D1", "technical_drift", origin="expert")
    with pytest.raises(ValueError, match="at most 5"):
        validate_structure_rules(sm)


def test_semantic_layer_rule_enforced():
    sm = expert_structure()
    sm.add_edge("maturity_social", "cost_overrun", origin="expert")  # skips 2 layers
    with pytest.raises(ValueError, match="semantic hierarchy"):
        validate_structure_rules(sm)


def test_single_target_rule_enforced():
    sm = StructureModel()
    sm.add_edge("maturity_social", "D1", origin="expert")
    sm.add_edge("D2", "organizational_drift", origin="expert")  # D1 dangling sink? no: D1 -> nothing
    with pytest.raises(ValueError, match="target sink"):
        validate_structure_rules(sm)


def test_notears_recovers_maturity_to_drift_signal(dataset):
    learned = learn_structure(dataset.frame, w_threshold=0.05)
    report = edge_agreement(learned)
    # NOTEARS on discretized observational data won't recover everything,
    # but it must find a meaningful share of the generator's edges.
    assert report["recall"] >= 0.2, report
    assert report["n_learned_edges"] > 0


def test_do_intervention_reduces_overrun(service):
    result = service.counterfactual(
        {f"maturity_{d}": {5: 1.0} for d in ("social", "contract", "results", "interface")}
    )
    baseline, intervened = result["baseline"], result["intervened"]
    bad = ["10_to_100pct", "gte_100pct"]
    p_bad_before = sum(baseline.get(c, 0.0) for c in bad)
    p_bad_after = sum(intervened.get(c, 0.0) for c in bad)
    assert p_bad_after < p_bad_before


def test_soft_evidence_shifts_posterior(service):
    from datetime import datetime

    from pm_engine.schemas import EvidenceConfidenceMatrix, EvidenceConfidenceRow

    matrix = EvidenceConfidenceMatrix(
        project_id="P01", generated_at=datetime(2024, 1, 1), source_trace_count=2,
        rows=(EvidenceConfidenceRow(node="D8", distribution={"1": 0.9, "0": 0.1}),),
    )
    baseline = service.marginal()
    updated = service.inject_soft_evidence(matrix)
    assert abs(sum(updated.values()) - 1.0) < 1e-6
    # Strong evidence of optimism bias must raise severe-overrun probability.
    assert updated["10_to_100pct"] + updated["gte_100pct"] > baseline["10_to_100pct"] + baseline["gte_100pct"]
