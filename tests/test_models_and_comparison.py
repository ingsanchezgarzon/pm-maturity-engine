import pytest

from pm_engine.comparison import run_comparison
from pm_engine.models import MaturityMDP, SupervisedOverrunModel, TopologyProfiler
from pm_engine.models.base import CounterfactualNotSupported
from pm_engine.synthetic_data import generate


@pytest.fixture(scope="module")
def frame():
    return generate(n_projects=10, n_months=24, seed=11).frame


def test_supervised_produces_distributions(frame):
    model = SupervisedOverrunModel().fit(frame)
    proba = model.predict_overrun_proba(frame.head(20))
    assert (abs(proba.sum(axis=1) - 1.0) < 1e-6).all()
    assert model.explain()["permutation_importances"]


def test_kmeans_three_named_topologies(frame):
    model = TopologyProfiler().fit(frame)
    assert set(model.cluster_names.values()) == {
        "Chaotic Agile", "Bureaucratic Rigid", "Optimized Resilient"
    }
    assigned = model.assign(frame.head(30))
    assert {"topology", "centroid_distance", "silhouette"} <= set(assigned.columns)
    assert model.silhouette is not None


def test_mdp_value_iteration_converges_and_paths(frame):
    model = MaturityMDP().fit(frame)
    assert model.sweep_history[-1]["delta"] < model.theta
    path = model.policy_path(("low", "drifting"))
    assert path and path[0]["action"] in model.explain()["optimal_policy"].values()


def test_correlational_models_refuse_counterfactuals(frame):
    for model in (SupervisedOverrunModel().fit(frame), TopologyProfiler().fit(frame), MaturityMDP().fit(frame)):
        assert not model.supports_counterfactual
        with pytest.raises(CounterfactualNotSupported):
            model.intervene({"maturity_social": {5: 1.0}})


def test_comparison_demonstrates_thesis_conclusion(frame):
    report = run_comparison(frame, seed=3)
    by_paradigm = {r.paradigm: r for r in report.reports}
    assert set(by_paradigm) == {"supervised", "unsupervised", "reinforcement", "causal"}
    for paradigm in ("supervised", "unsupervised", "reinforcement"):
        assert by_paradigm[paradigm].counterfactual_refusal is not None
        assert by_paradigm[paradigm].counterfactual_answer is None
    causal = by_paradigm["causal"]
    assert causal.counterfactual_answer is not None
    assert causal.counterfactual_l1_error_vs_ground_truth is not None
    assert causal.counterfactual_l1_error_vs_ground_truth < 2.0  # L1 max for distributions
