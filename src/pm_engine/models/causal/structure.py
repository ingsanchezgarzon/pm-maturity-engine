"""Causal DAG structure: expert prior (thesis Ch. 5) + NOTEARS learning.

Two sources of structure, deliberately contrasted for didactic value:

* `expert_structure()` — the thesis hierarchy hardcoded as an expert prior:
  Invariant inputs (maturity domains, transformation indices)
      -> Synthetic drift-factor nodes D1-D12
      -> Drift categories (organizational / technical / structural)
      -> Cost overrun target.
* `learn_structure()` — CausalNex's linear NOTEARS learns edges purely from
  the unified state table; `edge_agreement()` scores it against the prior.
"""

from __future__ import annotations

import pandas as pd
from causalnex.structure import StructureModel
from causalnex.structure.notears import from_pandas

from pm_engine.schemas import DRIFT_CATEGORY_MAP, DriftCategory, DriftFactor, MaturityDomain

TARGET_NODE = "cost_overrun"

INPUT_NODES: list[str] = [f"maturity_{d.value}" for d in MaturityDomain] + [
    "rci",
    "drift_delta",
    "inertia",
]
SYNTHETIC_NODES: list[str] = [d.value for d in DriftFactor]
CATEGORY_NODES: list[str] = [c.value for c in DriftCategory]

# Semantic layers (Ch. 4 rule: no edge may skip a layer or point backwards).
LAYERS: dict[str, int] = (
    {n: 0 for n in INPUT_NODES}
    | {n: 1 for n in SYNTHETIC_NODES}
    | {n: 2 for n in CATEGORY_NODES}
    | {TARGET_NODE: 3}
)

# Domain -> drift factor governance (Ch. 5, Fig. 5.7).
_DOMAIN_EDGES: list[tuple[str, str]] = [
    ("maturity_social", "D1"), ("maturity_social", "D2"), ("maturity_social", "D12"),
    ("maturity_contract", "D3"), ("maturity_contract", "D4"), ("maturity_contract", "D5"),
    ("maturity_results", "D6"), ("maturity_results", "D7"), ("maturity_results", "D8"),
    ("maturity_results", "D9"),
    ("maturity_interface", "D10"), ("maturity_interface", "D11"),
    # Transformation invariants act on organizational/structural drifts.
    ("rci", "D1"), ("rci", "D2"),
    ("inertia", "D10"),
]


def expert_structure() -> StructureModel:
    """The thesis Ch. 5 hierarchy as a CausalNex StructureModel."""
    sm = StructureModel()
    sm.add_edges_from(_DOMAIN_EDGES, origin="expert")
    for drift, category in DRIFT_CATEGORY_MAP.items():
        sm.add_edge(drift.value, category.value, origin="expert")
    for category in DriftCategory:
        sm.add_edge(category.value, TARGET_NODE, origin="expert")
    validate_semantic_layers(sm)
    return sm


def validate_semantic_layers(sm: StructureModel) -> None:
    """Ch. 4 semantic rule: edges must go exactly one layer forward."""
    for u, v in sm.edges:
        lu, lv = LAYERS.get(u), LAYERS.get(v)
        if lu is None or lv is None:
            raise ValueError(f"edge ({u} -> {v}) uses a node outside the semantic model")
        if lv != lu + 1:
            raise ValueError(
                f"edge ({u} -> {v}) violates the semantic hierarchy "
                f"(layer {lu} -> {lv}); edges must advance exactly one layer"
            )


def learn_structure(
    frame: pd.DataFrame,
    w_threshold: float = 0.15,
    max_iter: int = 100,
) -> StructureModel:
    """Linear NOTEARS structure learning over the numeric unified-state columns."""
    numeric = frame[[c for c in frame.columns if c in LAYERS]].astype(float)
    sm = from_pandas(numeric, w_threshold=w_threshold, max_iter=max_iter)
    sm.remove_edges_below_threshold(w_threshold)
    return sm


def edge_agreement(
    learned: StructureModel,
    reference: StructureModel | None = None,
) -> dict:
    """Compare a learned structure against the expert prior.

    Returns precision/recall over directed edges plus the edge lists —
    the didactic artifact showing where data agrees with theory.
    """
    reference = reference or expert_structure()
    ref_edges = set(reference.edges)
    got_edges = set(learned.edges)
    true_pos = ref_edges & got_edges
    reversed_edges = {(u, v) for (u, v) in got_edges if (v, u) in ref_edges}
    return {
        "n_reference_edges": len(ref_edges),
        "n_learned_edges": len(got_edges),
        "recovered": sorted(true_pos),
        "reversed": sorted(reversed_edges),
        "spurious": sorted(got_edges - ref_edges - reversed_edges),
        "missed": sorted(ref_edges - got_edges),
        "precision": len(true_pos) / len(got_edges) if got_edges else 0.0,
        "recall": len(true_pos) / len(ref_edges) if ref_edges else 0.0,
    }
