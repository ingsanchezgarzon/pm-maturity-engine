"""Multi-paradigm comparative evaluation — the thesis conclusion, executable.

For each of the four engines this routine reports:
* predictive metrics on held-out data (accuracy, macro AUC, Brier score),
* the paradigm-native explanation artifact,
* a counterfactual challenge: P(cost_overrun | do(maturity_social=5)).
  Correlational engines refuse by contract (CounterfactualNotSupported);
  the causal engine answers, and its answer is scored against the synthetic
  generator's interventional ground truth — demonstrating that only causal
  AI executes 'what if we change the organizational matrix tomorrow?'
  without needing new training distributions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from pm_engine.models.base import TARGET_COLUMN, CounterfactualNotSupported, PMMaturityModel
from pm_engine.models.causal_model import CausalOverrunModel
from pm_engine.models.reinforcement import MaturityMDP
from pm_engine.models.supervised import SupervisedOverrunModel
from pm_engine.models.unsupervised import TopologyProfiler
from pm_engine.schemas import MaturityDomain
from pm_engine.synthetic_data import interventional_overrun_distribution

CLASSES = ["lt_1pct", "1_to_10pct", "10_to_100pct", "gte_100pct"]


@dataclass
class ModelReport:
    name: str
    paradigm: str
    accuracy: float | None
    macro_auc: float | None
    brier: float | None
    supports_counterfactual: bool
    counterfactual_answer: dict | None
    counterfactual_refusal: str | None
    counterfactual_l1_error_vs_ground_truth: float | None
    explanation: dict[str, Any] = field(default_factory=dict)


@dataclass
class ComparativeReport:
    reports: list[ModelReport]
    ground_truth_interventional: dict[str, float]
    conclusion: str

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "model": r.name,
                    "paradigm": r.paradigm,
                    "accuracy": r.accuracy,
                    "macro_auc": r.macro_auc,
                    "brier": r.brier,
                    "counterfactual": "yes" if r.supports_counterfactual else "refused",
                    "cf_L1_error": r.counterfactual_l1_error_vs_ground_truth,
                }
                for r in self.reports
            ]
        )


def _proba_matrix(proba: pd.DataFrame) -> np.ndarray:
    """Align probability columns to the canonical class order."""
    aligned = pd.DataFrame(0.0, index=proba.index, columns=CLASSES)
    for c in proba.columns:
        if c in aligned.columns:
            aligned[c] = proba[c]
    row_sums = aligned.sum(axis=1).replace(0, 1)
    return aligned.div(row_sums, axis=0).to_numpy()


def _predictive_metrics(model: PMMaturityModel, test: pd.DataFrame) -> tuple[float, float | None, float]:
    y_true = test[TARGET_COLUMN].astype(str)
    proba = _proba_matrix(model.predict_overrun_proba(test))
    y_pred = [CLASSES[i] for i in proba.argmax(axis=1)]
    accuracy = float(accuracy_score(y_true, y_pred))
    onehot = pd.get_dummies(y_true)
    for c in CLASSES:
        if c not in onehot.columns:
            onehot[c] = 0
    onehot = onehot[CLASSES].to_numpy()
    brier = float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))
    try:
        auc = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=CLASSES))
    except ValueError:
        auc = None  # a class can be absent from a small test split
    return accuracy, auc, brier


def run_comparison(
    frame: pd.DataFrame,
    test_fraction: float = 0.2,
    seed: int = 0,
    counterfactual_domain: MaturityDomain = MaturityDomain.SOCIAL,
    counterfactual_level: int = 5,
) -> ComparativeReport:
    rng = np.random.default_rng(seed)
    mask = rng.random(len(frame)) < test_fraction
    train, test = frame[~mask], frame[mask]

    models: list[PMMaturityModel] = [
        SupervisedOverrunModel(random_state=seed),
        TopologyProfiler(random_state=seed),
        MaturityMDP(),
        CausalOverrunModel(learn_from_data=True),
    ]

    node = f"maturity_{counterfactual_domain.value}"
    ground_truth = interventional_overrun_distribution(
        {counterfactual_domain: counterfactual_level}
    ).to_dict()

    reports: list[ModelReport] = []
    for model in models:
        model.fit(train)
        accuracy, auc, brier = _predictive_metrics(model, test)

        cf_answer = cf_refusal = cf_error = None
        try:
            result = model.intervene({node: {counterfactual_level: 1.0}})
            cf_answer = result
            intervened = result["intervened"]
            cf_error = float(
                sum(abs(intervened.get(c, 0.0) - ground_truth.get(c, 0.0)) for c in CLASSES)
            )
        except CounterfactualNotSupported as exc:
            cf_refusal = str(exc)

        reports.append(
            ModelReport(
                name=model.name,
                paradigm=model.paradigm,
                accuracy=accuracy,
                macro_auc=auc,
                brier=brier,
                supports_counterfactual=model.supports_counterfactual,
                counterfactual_answer=cf_answer,
                counterfactual_refusal=cf_refusal,
                counterfactual_l1_error_vs_ground_truth=cf_error,
                explanation=model.explain(),
            )
        )

    conclusion = (
        "Correlation-based paradigms (supervised, unsupervised, RL) can match "
        "or beat the causal model on held-out predictive metrics because they "
        "mirror the historical distribution. But asked "
        f"'what if we set {node}={counterfactual_level} tomorrow?', all three "
        "refuse by construction, while the causal Bayesian network answers "
        "through graph surgery (do-calculus) and its answer is scored against "
        "the generator's interventional ground truth. Causal AI is the only "
        "paradigm whose model object encodes what would change under action, "
        "not merely what co-occurred."
    )
    return ComparativeReport(reports=reports, ground_truth_interventional=ground_truth, conclusion=conclusion)
