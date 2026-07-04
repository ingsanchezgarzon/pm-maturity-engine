"""NeuralX — nonlinear neural structure learning (NOTEARS-MLP via PyTorch).

Wraps `causalnex.structure.pytorch.from_pandas`, which parameterizes each
structural equation with an MLP and applies the NOTEARS acyclicity
constraint to the first-layer weights. Compared to linear NOTEARS this can
capture the saturating, threshold-like effect of maturity levels on drift
probabilities (the thesis Table 5.3 weights are decidedly nonlinear).
"""

from __future__ import annotations

import pandas as pd
from causalnex.structure import StructureModel
from causalnex.structure.pytorch import from_pandas as notears_mlp_from_pandas

from pm_engine.models.causal.structure import LAYERS


def learn_structure_neural(
    frame: pd.DataFrame,
    w_threshold: float = 0.15,
    hidden_layer_units: list[int] | None = None,
    max_iter: int = 100,
    use_bias: bool = True,
) -> StructureModel:
    """NOTEARS-MLP over the numeric unified-state columns."""
    numeric = frame[[c for c in frame.columns if c in LAYERS]].astype(float)
    sm = notears_mlp_from_pandas(
        numeric,
        hidden_layer_units=hidden_layer_units or [8],
        w_threshold=w_threshold,
        max_iter=max_iter,
        use_bias=use_bias,
    )
    sm.remove_edges_below_threshold(w_threshold)
    return sm
