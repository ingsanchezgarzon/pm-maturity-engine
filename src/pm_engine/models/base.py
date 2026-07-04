"""MODULE 2 — polymorphic interface shared by the four ML/AI paradigms.

The interface makes the thesis conclusion executable: every engine must
declare whether it supports counterfactual intervention. Correlational
engines (supervised, unsupervised, RL-on-historical-data) return False
and raise on `intervene`; only the causal engine implements it.
"""

from __future__ import annotations

import abc
from typing import Any

import pandas as pd

FEATURE_COLUMNS = [
    "maturity_social",
    "maturity_contract",
    "maturity_results",
    "maturity_interface",
    "maturity_global",
    "rci",
    "drift_delta",
    "inertia",
    "cpi",
    "spi",
]
TARGET_COLUMN = "overrun_class"


class CounterfactualNotSupported(NotImplementedError):
    """Raised by correlational paradigms when asked a do() question."""


class PMMaturityModel(abc.ABC):
    """Common contract: fit on the unified state table, predict P(overrun),
    explain yourself, and answer (or refuse) counterfactual questions."""

    name: str = "abstract"
    paradigm: str = "abstract"

    @abc.abstractmethod
    def fit(self, frame: pd.DataFrame) -> "PMMaturityModel":
        """Train on the unified-state feature table."""

    @abc.abstractmethod
    def predict_overrun_proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Per-row distribution over the 4 cost-overrun classes."""

    @abc.abstractmethod
    def explain(self) -> dict[str, Any]:
        """Paradigm-native explanation artifact (coefficients, centroids,
        policy table, or CPDs/graph)."""

    @property
    def supports_counterfactual(self) -> bool:
        return False

    def intervene(self, interventions: dict[str, Any]) -> dict[str, Any]:
        """Answer do(X=x): P(overrun | do(...)). Correlational models refuse."""
        raise CounterfactualNotSupported(
            f"{self.name} ({self.paradigm}) models historical correlations only; "
            "it cannot answer interventional questions. Use the causal engine."
        )
