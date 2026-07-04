"""Observer Agent (claude-sonnet-5) — traces -> probabilistic evidence.

Monitors plain-text logs and weekly traces, converts them into an
EvidenceConfidenceMatrix (per-node state distributions with non-absolute
confidence), and feeds the matrix to the causal inference engine to update
P(cost overrun). The mock backend detects drift-factor keywords and assigns
calibrated (never 0/1) confidences.
"""

from __future__ import annotations

from datetime import datetime, timezone

from pm_engine.agents.base import AgentBackend
from pm_engine.models.causal.inference import CausalInferenceService
from pm_engine.schemas import (
    EvidenceConfidenceMatrix,
    EvidenceConfidenceRow,
    TraceEvent,
)

# Mock heuristics: trace keywords -> (drift node, confidence that it fired).
_KEYWORD_RULES: list[tuple[str, str, float]] = [
    ("silo", "D2", 0.85),
    ("unclear", "D2", 0.6),
    ("scope creep", "D5", 0.9),
    ("assumed", "D5", 0.6),
    ("contingency", "D4", 0.8),
    ("late", "D11", 0.75),
    ("slipped", "D11", 0.7),
    ("rework", "D9", 0.85),
    ("inspection failed", "D9", 0.9),
    ("report shows green", "D7", 0.85),
    ("best-case", "D8", 0.7),
    ("steering meeting inconclusive", "D1", 0.7),
    ("no dashboard", "D6", 0.8),
    ("revision lost", "D10", 0.8),
    ("not sharing", "D12", 0.75),
]


class ObserverAgent:
    model_id = "claude-sonnet-5"

    def __init__(self, backend: AgentBackend | None = None):
        # The mock path is fully deterministic keyword logic; a real backend
        # would classify each trace with the LLM and emit the same schema.
        self.backend = backend

    def observe(self, project_id: str, traces: list[TraceEvent]) -> EvidenceConfidenceMatrix | None:
        """Convert traces to per-node confidence distributions.

        Multiple sightings of the same drift are combined via noisy-OR, so
        confidence grows with corroborating traces but never reaches 1.
        """
        if not traces:
            return None
        belief: dict[str, float] = {}
        for trace in traces:
            lowered = trace.text.lower()
            for keyword, node, confidence in _KEYWORD_RULES:
                if keyword in lowered:
                    prior = belief.get(node, 0.0)
                    belief[node] = 1.0 - (1.0 - prior) * (1.0 - confidence)  # noisy-OR
        if not belief:
            return None
        rows = tuple(
            EvidenceConfidenceRow(
                node=node,
                distribution={"1": round(min(p, 0.99), 4), "0": round(1 - min(p, 0.99), 4)},
            )
            for node, p in sorted(belief.items())
        )
        return EvidenceConfidenceMatrix(
            project_id=project_id,
            generated_at=datetime.now(timezone.utc),
            source_trace_count=len(traces),
            rows=rows,
        )

    def update_overrun(
        self,
        service: CausalInferenceService,
        project_id: str,
        traces: list[TraceEvent],
    ) -> dict[str, float]:
        """End-to-end: traces -> evidence matrix -> updated P(cost overrun)."""
        matrix = self.observe(project_id, traces)
        if matrix is None:
            return service.marginal()
        return service.inject_soft_evidence(matrix)
