"""Supervised block: Maturity predictors -> P(cost overrun class).

Two pipelines are fit and the better (by held-out log-loss) is kept:
* logistic regression (interpretable coefficients),
* gradient boosting (nonlinear benchmark, permutation importances).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pm_engine.models.base import FEATURE_COLUMNS, TARGET_COLUMN, PMMaturityModel


class SupervisedOverrunModel(PMMaturityModel):
    name = "supervised_classifier"
    paradigm = "supervised"

    def __init__(self, random_state: int = 0):
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.chosen: str | None = None
        self.classes_: list[str] = []
        self._importances: dict[str, float] = {}
        self._coefficients: dict[str, dict[str, float]] | None = None

    def fit(self, frame: pd.DataFrame) -> "SupervisedOverrunModel":
        X = frame[FEATURE_COLUMNS].astype(float)
        y = frame[TARGET_COLUMN].astype(str)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )

        candidates: dict[str, Pipeline] = {
            "logistic_regression": Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=2000, random_state=self.random_state)),
                ]
            ),
            "gradient_boosting": Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("clf", GradientBoostingClassifier(random_state=self.random_state)),
                ]
            ),
        }
        losses: dict[str, float] = {}
        for label, pipe in candidates.items():
            pipe.fit(X_tr, y_tr)
            losses[label] = log_loss(y_val, pipe.predict_proba(X_val), labels=sorted(y.unique()))

        self.chosen = min(losses, key=losses.get)
        self.pipeline = candidates[self.chosen]
        self.pipeline.fit(X, y)
        self.classes_ = list(self.pipeline.named_steps["clf"].classes_)

        perm = permutation_importance(
            self.pipeline, X, y, n_repeats=10, random_state=self.random_state, scoring="neg_log_loss"
        )
        self._importances = dict(zip(FEATURE_COLUMNS, perm.importances_mean.round(5)))
        clf = self.pipeline.named_steps["clf"]
        if isinstance(clf, LogisticRegression):
            self._coefficients = {
                cls: dict(zip(FEATURE_COLUMNS, coefs.round(4)))
                for cls, coefs in zip(clf.classes_, clf.coef_)
            }
        else:
            self._coefficients = None
        return self

    def predict_overrun_proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.pipeline is None:
            raise RuntimeError("fit first")
        proba = self.pipeline.predict_proba(frame[FEATURE_COLUMNS].astype(float))
        return pd.DataFrame(proba, columns=self.classes_, index=frame.index)

    def explain(self) -> dict[str, Any]:
        return {
            "chosen_pipeline": self.chosen,
            "permutation_importances": self._importances,
            "coefficients_per_class": self._coefficients,
            "note": (
                "Importances quantify predictive association, NOT causal "
                "effect. A confounded feature can rank first here while "
                "having zero interventional leverage."
            ),
        }
