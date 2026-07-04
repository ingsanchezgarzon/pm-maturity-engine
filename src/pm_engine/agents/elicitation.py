"""Elicitation Agent (claude-fable-5) — post-mortems -> candidate causal edges.

Ingests public post-mortems of organizational transformations or failed
megaprojects and proposes drift events, causal edges, and prior node
distributions. Output is a strict JSON schema (`ElicitationResult`) that
translates directly into CausalNex StructureModel edges — after passing
validation: node whitelist, semantic-layer direction, and DAG preservation.
"""

from __future__ import annotations

import json

from causalnex.structure import StructureModel
from pydantic import BaseModel, ConfigDict, Field, field_validator

from pm_engine.agents.base import AgentBackend, MockBackend
from pm_engine.models.causal.structure import LAYERS, validate_semantic_layers

_SYSTEM = """You are a causal-structure elicitation analyst for project
management research. From the post-mortem text, extract drift events and
propose causal edges among ONLY these nodes: {nodes}.
Respond with JSON: {{"drift_events": [...], "proposed_edges":
[{{"source": ..., "target": ..., "rationale": ..., "confidence": 0-1}}],
"prior_distributions": {{node: {{state: prob}}}}}}. No other text."""


class ProposedEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    target: str
    rationale: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)


class ElicitationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    drift_events: list[str] = Field(default_factory=list)
    proposed_edges: list[ProposedEdge] = Field(default_factory=list)
    prior_distributions: dict[str, dict[str, float]] = Field(default_factory=dict)

    @field_validator("prior_distributions")
    @classmethod
    def _distributions_sum(cls, v: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        for node, dist in v.items():
            if abs(sum(dist.values()) - 1.0) > 1e-6:
                raise ValueError(f"prior for '{node}' does not sum to 1")
        return v


_MOCK_RESPONSE = json.dumps(
    {
        "drift_events": [
            "reorganization left ownership of interface deliverables ambiguous",
            "PM replaced mid-project without handover",
        ],
        "proposed_edges": [
            {"source": "rci", "target": "D1", "rationale": "role confusion preceded PM misassignment", "confidence": 0.8},
            {"source": "maturity_social", "target": "D2", "rationale": "silo formation after restructuring", "confidence": 0.7},
        ],
        "prior_distributions": {"D1": {"0": 0.6, "1": 0.4}},
    }
)


class ElicitationAgent:
    model_id = "claude-fable-5"

    def __init__(self, backend: AgentBackend | None = None):
        self.backend = backend or MockBackend(self.model_id, default=_MOCK_RESPONSE)

    def elicit(self, post_mortem_text: str) -> ElicitationResult:
        raw = self.backend.complete(
            _SYSTEM.format(nodes=sorted(LAYERS)), post_mortem_text
        )
        return ElicitationResult.model_validate_json(raw)

    def apply_to_structure(
        self,
        result: ElicitationResult,
        structure: StructureModel,
        min_confidence: float = 0.5,
    ) -> StructureModel:
        """Merge accepted edges into a copy of the structure, enforcing the
        node whitelist, semantic layering, and acyclicity."""
        merged = structure.copy()
        for edge in result.proposed_edges:
            if edge.confidence < min_confidence:
                continue
            if edge.source not in LAYERS or edge.target not in LAYERS:
                raise ValueError(f"edge {edge.source}->{edge.target} uses non-whitelisted nodes")
            merged.add_edge(edge.source, edge.target, origin="learned")
        validate_semantic_layers(merged)  # implies acyclicity for a layered DAG
        return merged
