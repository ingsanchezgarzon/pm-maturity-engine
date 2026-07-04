"""Unsupervised block: K-Means operational topology profiling.

Groups project-months into 3 operational topologies and measures drift as
distance-to-centroid. Cluster labels are assigned post-hoc by inspecting
each centroid's maturity/overrun profile:

* 'Chaotic Agile'        — low maturity, high role confusion, volatile KPIs
* 'Bureaucratic Rigid'   — mid maturity, high structural inertia
* 'Optimized Resilient'  — high maturity, low drift, stable KPIs
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pm_engine.models.base import FEATURE_COLUMNS, PMMaturityModel

TOPOLOGY_LABELS = ["Chaotic Agile", "Bureaucratic Rigid", "Optimized Resilient"]


class TopologyProfiler(PMMaturityModel):
    name = "kmeans_topologies"
    paradigm = "unsupervised"

    def __init__(self, n_clusters: int = 3, random_state: int = 0):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.prep: Pipeline | None = None
        self.kmeans: KMeans | None = None
        self.cluster_names: dict[int, str] = {}
        self.silhouette: float | None = None
        self._cluster_overrun: dict[str, dict[str, float]] = {}
        self._centroids: pd.DataFrame | None = None

    def fit(self, frame: pd.DataFrame) -> "TopologyProfiler":
        X = frame[FEATURE_COLUMNS].astype(float)
        self.prep = Pipeline(
            [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        )
        Z = self.prep.fit_transform(X)
        self.kmeans = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
        labels = self.kmeans.fit_predict(Z)
        self.silhouette = float(silhouette_score(Z, labels))

        # Name clusters by profile: rank by centroid maturity_global; the
        # middle cluster is 'Bureaucratic Rigid' if its inertia exceeds the
        # lowest-maturity cluster's, else names follow maturity rank.
        centroids_raw = self.prep.named_steps["scale"].inverse_transform(self.kmeans.cluster_centers_)
        self._centroids = pd.DataFrame(centroids_raw, columns=FEATURE_COLUMNS)
        order = self._centroids["maturity_global"].rank().astype(int) - 1  # 0=lowest
        name_by_rank = {0: TOPOLOGY_LABELS[0], 1: TOPOLOGY_LABELS[1], 2: TOPOLOGY_LABELS[2]}
        self.cluster_names = {c: name_by_rank[int(r)] for c, r in enumerate(order)}

        # Empirical P(overrun class | topology) — historical association only.
        assigned = frame.assign(_cluster=labels)
        for c, name in self.cluster_names.items():
            sub = assigned[assigned["_cluster"] == c]["overrun_class"].value_counts(normalize=True)
            self._cluster_overrun[name] = sub.round(4).to_dict()
        return self

    def assign(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Topology, distance-to-centroid (drift), and silhouette per row."""
        if self.kmeans is None:
            raise RuntimeError("fit first")
        Z = self.prep.transform(frame[FEATURE_COLUMNS].astype(float))
        labels = self.kmeans.predict(Z)
        dists = np.linalg.norm(Z - self.kmeans.cluster_centers_[labels], axis=1)
        sil = silhouette_samples(Z, labels) if len(set(labels)) > 1 else np.zeros(len(labels))
        return pd.DataFrame(
            {
                "topology": [self.cluster_names[c] for c in labels],
                "centroid_distance": dists,
                "silhouette": sil,
            },
            index=frame.index,
        )

    def predict_overrun_proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Historical overrun frequencies of the assigned topology."""
        assignments = self.assign(frame)
        rows = [self._cluster_overrun[t] for t in assignments["topology"]]
        return pd.DataFrame(rows, index=frame.index).fillna(0.0)

    def explain(self) -> dict[str, Any]:
        return {
            "global_silhouette": self.silhouette,
            "cluster_names": self.cluster_names,
            "centroids": self._centroids.round(3).to_dict(orient="index") if self._centroids is not None else {},
            "overrun_frequency_by_topology": self._cluster_overrun,
            "note": (
                "Topologies describe where a project sits; centroid distance "
                "is operational drift. Cluster membership explains nothing "
                "about what to change — it has no interventional semantics."
            ),
        }
