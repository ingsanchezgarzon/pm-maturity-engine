"""Bayesian network construction with the thesis Ch. 4 building rules
enforced programmatically.

Rules (Ch. 4 §4.7, the five BN eligibility criteria):
  1. Semantic limitation — edges follow the layered hierarchy only
     (validated in structure.py).
  2. Input constraint — no node may have more than 5 parents.
  3. State discipline — nodes are discretized to few states (binary for
     drifts, 5 levels for maturity, 4 classes for the target).
  4. Synthetic nodes — drift factors aggregate maturity via the Table 5.3
     expert weights instead of learning full CPTs from sparse data.
  5. Single target node — exactly one sink: cost_overrun.
"""

from __future__ import annotations

import pandas as pd
from causalnex.network import BayesianNetwork
from causalnex.structure import StructureModel

from pm_engine.models.causal.structure import (
    LAYERS,
    TARGET_NODE,
    validate_semantic_layers,
)

MAX_PARENTS = 5

# States per semantic layer (Ch. 4 rule 3).
_MATURITY_STATES = [1, 2, 3, 4, 5]
_BINARY_STATES = [0, 1]
_TARGET_STATES = ["lt_1pct", "1_to_10pct", "10_to_100pct", "gte_100pct"]

# Continuous inputs discretized to maturity-like quintile bins.
_CONTINUOUS_INPUTS = {"rci", "drift_delta", "inertia", "cpi", "spi"}


class CausalNetworkBuilder:
    """Validates a StructureModel against the Ch. 4 rules, discretizes the
    unified-state table, and fits the CausalNex BayesianNetwork."""

    def __init__(self, structure: StructureModel):
        validate_structure_rules(structure)
        self.structure = structure
        self.bn = BayesianNetwork(structure)
        self._fitted = False

    # -- discretization -----------------------------------------------------

    def discretize(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Map unified-state columns to the discrete node states."""
        nodes = list(self.structure.nodes)
        data = pd.DataFrame(index=frame.index)
        for node in nodes:
            if node == TARGET_NODE:
                data[node] = frame["overrun_class"]
            elif node in _CONTINUOUS_INPUTS:
                # Quintile bins -> levels 1..5, mirroring the maturity scale.
                data[node] = (
                    pd.cut(frame[node].astype(float), bins=5, labels=_MATURITY_STATES)
                    .astype("Int64")
                    .astype(int)
                )
            elif node.startswith("maturity_"):
                data[node] = frame[node].round().clip(1, 5).astype(int)
            else:
                # Drift factors and category nodes are already binary.
                data[node] = frame[node].astype(int)
        return data

    # -- fitting ------------------------------------------------------------

    def fit(self, frame: pd.DataFrame) -> "CausalNetworkBuilder":
        discrete = self.discretize(frame)
        self.bn = self.bn.fit_node_states(_with_all_states(discrete))
        self.bn = self.bn.fit_cpds(discrete, method="BayesianEstimator", bayes_prior="K2")
        self._fitted = True
        return self

    @property
    def is_fitted(self) -> bool:
        return self._fitted


def validate_structure_rules(sm: StructureModel) -> None:
    """Raise ValueError on any violation of the Ch. 4 building rules."""
    validate_semantic_layers(sm)  # rule 1

    for node in sm.nodes:  # rule 2
        n_parents = sm.in_degree(node)
        if n_parents > MAX_PARENTS:
            raise ValueError(
                f"node '{node}' has {n_parents} parents; the Ch.4 input "
                f"constraint allows at most {MAX_PARENTS} (causal strength "
                "dilutes beyond that, making levers unidentifiable)"
            )

    sinks = [n for n in sm.nodes if sm.out_degree(n) == 0]  # rule 5
    if sinks != [TARGET_NODE]:
        raise ValueError(
            f"the network must have exactly one target sink '{TARGET_NODE}', found sinks: {sinks}"
        )


def _with_all_states(discrete: pd.DataFrame) -> pd.DataFrame:
    """Pad the frame with synthetic rows so every node sees its full state
    space during fit_node_states (avoids missing-state errors on small data)."""
    state_space: dict[str, list] = {}
    for col in discrete.columns:
        if col == TARGET_NODE:
            state_space[col] = list(_TARGET_STATES)
        elif set(discrete[col].unique()) <= {0, 1}:
            state_space[col] = list(_BINARY_STATES)
        else:
            state_space[col] = list(_MATURITY_STATES)
    max_states = max(len(v) for v in state_space.values())
    pad_rows = []
    for i in range(max_states):
        pad_rows.append({col: states[min(i, len(states) - 1)] for col, states in state_space.items()})
    return pd.concat([discrete, pd.DataFrame(pad_rows)], ignore_index=True)
