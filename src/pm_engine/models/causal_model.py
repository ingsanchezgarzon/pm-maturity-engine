"""Causal Bayesian Network engine adapted to the PMMaturityModel interface.

Composes the causal block (structure + network + inference) into the
polymorphic contract so it can be compared head-to-head with the three
correlational paradigms — and, uniquely, answer `intervene()`.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from causalnex.structure import StructureModel

from pm_engine.models.base import PMMaturityModel
from pm_engine.models.causal.inference import CausalInferenceService
from pm_engine.models.causal.network import CausalNetworkBuilder
from pm_engine.models.causal.structure import (
    TARGET_NODE,
    edge_agreement,
    expert_structure,
    learn_structure,
)
from pm_engine.schemas import EvidenceConfidenceMatrix


class CausalOverrunModel(PMMaturityModel):
    name = "causal_bayesian_network"
    paradigm = "causal"

    def __init__(self, structure: StructureModel | None = None, learn_from_data: bool = False):
        self._structure = structure
        self._learn_from_data = learn_from_data
        self.builder: CausalNetworkBuilder | None = None
        self.service: CausalInferenceService | None = None
        self._structure_report: dict | None = None

    def fit(self, frame: pd.DataFrame) -> "CausalOverrunModel":
        structure = self._structure or expert_structure()
        if self._learn_from_data:
            learned = learn_structure(frame)
            self._structure_report = edge_agreement(learned, expert_structure())
        self.builder = CausalNetworkBuilder(structure).fit(frame)
        self.service = CausalInferenceService(self.builder)
        return self

    def predict_overrun_proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Per-row posterior of the target given that row's maturity evidence."""
        if self.service is None:
            raise RuntimeError("fit first")
        discrete = self.builder.discretize(frame)
        evidence_nodes = [
            n for n in self.builder.structure.nodes
            if self.builder.structure.in_degree(n) == 0 and n in discrete.columns
        ]
        rows = []
        for _, r in discrete.iterrows():
            evidence = {n: r[n] for n in evidence_nodes}
            rows.append(self.service.marginal(TARGET_NODE, evidence))
        return pd.DataFrame(rows, index=frame.index).fillna(0.0)

    def explain(self) -> dict[str, Any]:
        sm = self.builder.structure if self.builder else expert_structure()
        return {
            "nodes": sorted(sm.nodes),
            "edges": sorted(sm.edges),
            "structure_learning_vs_expert": self._structure_report,
            "note": (
                "Edges are causal claims, auditable one by one. The same "
                "graph answers observation (seeing), intervention (doing), "
                "and counterfactual queries — the other three paradigms "
                "stop at seeing."
            ),
        }

    # -- the causal privileges -------------------------------------------------

    @property
    def supports_counterfactual(self) -> bool:
        return True

    def intervene(self, interventions: dict[str, Any]) -> dict[str, Any]:
        if self.service is None:
            raise RuntimeError("fit first")
        # Accept shorthand do(node)=state as well as full distributions.
        normalized = {
            node: (spec if isinstance(spec, dict) else {spec: 1.0})
            for node, spec in interventions.items()
        }
        return self.service.counterfactual(normalized)

    def inject_evidence(self, matrix: EvidenceConfidenceMatrix) -> dict[str, float]:
        if self.service is None:
            raise RuntimeError("fit first")
        return self.service.inject_soft_evidence(matrix)
