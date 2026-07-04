from datetime import datetime

import pytest

from pm_engine.agents import ElicitationAgent, NarratorAgent, ObserverAgent
from pm_engine.agents.narrator import NarrativeGuardrailError, verify_narrative
from pm_engine.audit import AuditLog
from pm_engine.ingestion import parse_trace_lines
from pm_engine.models.causal import (
    CausalInferenceService,
    CausalNetworkBuilder,
    expert_structure,
)
from pm_engine.synthetic_data import generate


@pytest.fixture(scope="module")
def service():
    frame = generate(n_projects=6, n_months=18, seed=5).frame
    return CausalInferenceService(CausalNetworkBuilder(expert_structure()).fit(frame))


def test_elicitation_proposes_valid_edges():
    agent = ElicitationAgent()
    result = agent.elicit("The reorganization left interface ownership ambiguous...")
    assert result.proposed_edges
    merged = agent.apply_to_structure(result, expert_structure())
    assert ("rci", "D1") in merged.edges


def test_observer_noisy_or_and_inference(service):
    traces = parse_trace_lines(
        "P01",
        [
            "2024-03-01T10:00:00 | chat | bob | teams working in silos again",
            "2024-03-08T10:00:00 | status_report | pmo | interface spec unclear, silo mentality",
        ],
    )
    agent = ObserverAgent()
    matrix = agent.observe("P01", traces)
    d2 = next(r for r in matrix.rows if r.node == "D2")
    assert 0.9 < d2.distribution["1"] < 1.0  # noisy-OR corroboration, never certainty
    posterior = agent.update_overrun(service, "P01", traces)
    assert abs(sum(posterior.values()) - 1.0) < 1e-6


def test_narrator_guardrail_rejects_hallucinated_numbers():
    with pytest.raises(NarrativeGuardrailError):
        verify_narrative("Risk drops by 42%", {"baseline": {"a": 0.5}, "delta": {"a": -0.1}})


def test_narrator_counterfactual_passes_guardrail(service):
    result = service.counterfactual({"maturity_social": {5: 1.0}})
    text = NarratorAgent().narrate_counterfactual(result)
    assert "do(maturity_social=5)" in text


def test_audit_log_commits_each_mutation(tmp_path):
    audit = AuditLog(tmp_path / "audit")
    sha1 = audit.record("model_fit", {"model": "causal_bayesian_network"})
    with audit.mutation("evidence_injection", {"node": "D2"}) as record:
        record["posterior"] = {"lt_1pct": 0.1}
    history = audit.history()
    assert len(history) == 2
    assert history[1]["sha"] == sha1[:10]
    assert "evidence_injection" in history[0]["message"]


def test_audit_mutation_commits_failures_too(tmp_path):
    audit = AuditLog(tmp_path / "audit")
    with pytest.raises(RuntimeError):
        with audit.mutation("structure_edit", {"edge": "x->y"}):
            raise RuntimeError("boom")
    history = audit.history()
    assert len(history) == 1
