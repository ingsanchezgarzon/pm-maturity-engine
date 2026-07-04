"""Inference layer: evidence injection, soft evidence, and do-calculus.

Wraps CausalNex's InferenceEngine with:
* hard evidence queries (`query(evidence=...)`),
* soft/virtual evidence — the Observer Agent emits confidence matrices
  rather than certainties; we marginalize hard-evidence queries over the
  confidence distribution (exact for single-node soft evidence, factored
  approximation across nodes),
* interventions via `do_intervention` (graph surgery, Pearl's do-operator),
* counterfactual scenario runner comparing baseline vs post-intervention
  posteriors of the target node.
"""

from __future__ import annotations

import itertools

from causalnex.inference import InferenceEngine

from pm_engine.models.causal.network import CausalNetworkBuilder
from pm_engine.models.causal.structure import TARGET_NODE
from pm_engine.schemas import EvidenceConfidenceMatrix


class CausalInferenceService:
    def __init__(self, builder: CausalNetworkBuilder):
        if not builder.is_fitted:
            raise ValueError("network must be fitted before inference")
        self.builder = builder
        self.engine = InferenceEngine(builder.bn)

    # -- queries --------------------------------------------------------------

    def marginal(self, node: str = TARGET_NODE, evidence: dict | None = None) -> dict:
        """Posterior distribution of `node` given hard evidence."""
        result = self.engine.query(evidence or {})
        return dict(result[node])

    def inject_soft_evidence(
        self,
        matrix: EvidenceConfidenceMatrix,
        node: str = TARGET_NODE,
    ) -> dict:
        """Posterior of `node` under probabilistic (non-absolute) evidence.

        P(node) = sum over joint evidence configurations e of
                  P(node | e) * prod_i P_i(e_i)
        treating the Observer's per-node confidences as independent —
        exact when the matrix has one row, a factored approximation otherwise.
        """
        rows = list(matrix.rows)
        node_states = [list(r.distribution.items()) for r in rows]
        posterior: dict[str, float] = {}
        for combo in itertools.product(*node_states):
            weight = 1.0
            evidence: dict = {}
            for row, (state, prob) in zip(rows, combo):
                weight *= prob
                evidence[row.node] = _coerce_state(state)
            if weight == 0.0:
                continue
            q = self.marginal(node, evidence)
            for s, p in q.items():
                posterior[s] = posterior.get(s, 0.0) + weight * p
        total = sum(posterior.values())
        return {s: p / total for s, p in posterior.items()}

    # -- interventions ----------------------------------------------------------

    def _full_distribution(self, node: str, state_distribution: dict) -> dict:
        """Expand a partial distribution over the node's complete state space
        (CausalNex's do_intervention requires every state present)."""
        coerced = {_coerce_state(k): float(v) for k, v in state_distribution.items()}
        states = self.builder.bn.node_states[node]
        unknown = set(coerced) - set(states)
        if unknown:
            raise ValueError(f"unknown states {unknown} for node '{node}' (states: {states})")
        return {s: coerced.get(s, 0.0) for s in states}

    def intervene(self, node: str, state_distribution: dict) -> dict:
        """Pearl do-operator: force `node` to a distribution, return target posterior."""
        self.engine.do_intervention(node, self._full_distribution(node, state_distribution))
        try:
            return self.marginal(TARGET_NODE)
        finally:
            self.engine.reset_do(node)

    def counterfactual(self, interventions: dict[str, dict]) -> dict:
        """Baseline vs do(interventions) on the cost-overrun target."""
        baseline = self.marginal(TARGET_NODE)
        applied: list[str] = []
        try:
            for node, dist in interventions.items():
                self.engine.do_intervention(node, self._full_distribution(node, dist))
                applied.append(node)
            intervened = self.marginal(TARGET_NODE)
        finally:
            for node in applied:
                self.engine.reset_do(node)
        return {
            "baseline": baseline,
            "intervened": intervened,
            "delta": {s: intervened.get(s, 0.0) - baseline.get(s, 0.0) for s in baseline},
            "interventions": interventions,
        }


def _coerce_state(state):
    """Evidence arrives as JSON strings; BN states may be ints."""
    if isinstance(state, str):
        try:
            return int(state)
        except ValueError:
            return state
    return state
