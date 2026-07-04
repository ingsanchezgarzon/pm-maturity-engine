"""Reinforcement learning sandbox: the project lifecycle as an MDP.

States  : (maturity band, drift level) — maturity bands come from the
          K-Means topologies' maturity ordering (low/mid/high), drift level
          from whether any drift factor fired that month.
Actions : maturity improvement interventions —
          'do_nothing', 'realign_roles' (social+), 'tighten_scope'
          (contract+), 'improve_controls' (results+), 'integrate_suppliers'
          (interface+).
Reward  : reduction of cost-overrun variance — r(s) = -Var(overrun_ratio | s)
          estimated from the historical table, minus an action cost.
Solver  : tabular Value Iteration with a per-sweep tracker exposing the
          greedy policy path from any start state.

Didactic caveat baked into `explain()`: transition probabilities are
estimated from *observational* history, so the 'optimal policy' inherits
every confounder — unlike do-calculus, it cannot claim causal validity.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pm_engine.models.base import PMMaturityModel

MATURITY_BANDS = ["low", "mid", "high"]        # tertiles of maturity_global
DRIFT_LEVELS = ["calm", "drifting"]            # any Dx fired this month?

ACTIONS: dict[str, dict] = {
    "do_nothing": {"cost": 0.00, "target_domain": None},
    "realign_roles": {"cost": 0.02, "target_domain": "maturity_social"},
    "tighten_scope": {"cost": 0.02, "target_domain": "maturity_contract"},
    "improve_controls": {"cost": 0.015, "target_domain": "maturity_results"},
    "integrate_suppliers": {"cost": 0.015, "target_domain": "maturity_interface"},
}

_DRIFT_COLUMNS = [f"D{i}" for i in range(1, 13)]


def _band(value: float, edges: tuple[float, float]) -> str:
    if value <= edges[0]:
        return "low"
    if value <= edges[1]:
        return "mid"
    return "high"


class MaturityMDP(PMMaturityModel):
    name = "value_iteration_mdp"
    paradigm = "reinforcement"

    def __init__(self, gamma: float = 0.9, theta: float = 1e-6, max_sweeps: int = 500):
        self.gamma = gamma
        self.theta = theta
        self.max_sweeps = max_sweeps
        self.states: list[tuple[str, str]] = [(m, d) for m in MATURITY_BANDS for d in DRIFT_LEVELS]
        self.values: dict[tuple[str, str], float] = {}
        self.policy: dict[tuple[str, str], str] = {}
        self.sweep_history: list[dict] = []
        self._rewards: dict[tuple[str, str], float] = {}
        self._transitions: dict[tuple[tuple[str, str], str], dict[tuple[str, str], float]] = {}
        self._band_edges: tuple[float, float] | None = None
        self._state_overrun: dict[tuple[str, str], dict[str, float]] = {}

    # -- MDP construction from the historical table ---------------------------

    def fit(self, frame: pd.DataFrame) -> "MaturityMDP":
        df = frame.sort_values(["project_id", "period"]).copy()
        q1, q2 = df["maturity_global"].quantile([1 / 3, 2 / 3])
        self._band_edges = (float(q1), float(q2))
        df["_m"] = df["maturity_global"].apply(lambda v: _band(v, self._band_edges))
        df["_d"] = np.where(df[_DRIFT_COLUMNS].sum(axis=1) > 0, "drifting", "calm")
        df["_state"] = list(zip(df["_m"], df["_d"]))

        # Reward: negative variance of overrun in the state, the thesis KPI
        # for stabilizing cost performance.
        for s in self.states:
            sub = df[df["_state"] == s]["overrun_ratio"]
            self._rewards[s] = -float(sub.var()) if len(sub) > 1 else 0.0
            cls = df[df["_state"] == s]["overrun_class"].value_counts(normalize=True)
            self._state_overrun[s] = cls.round(4).to_dict()

        # Observational month-to-month transitions per project.
        empirical: dict[tuple[str, str], dict[tuple[str, str], int]] = {}
        for _, g in df.groupby("project_id"):
            chain = list(g["_state"])
            for a, b in zip(chain, chain[1:]):
                empirical.setdefault(a, {}).setdefault(b, 0)
                empirical[a][b] += 1

        def _observed(s: tuple[str, str]) -> dict[tuple[str, str], float]:
            counts = empirical.get(s, {s: 1})
            total = sum(counts.values())
            return {t: c / total for t, c in counts.items()}

        # Action effect model: an intervention shifts probability mass one
        # maturity band up (with 60% success) and halves drift persistence.
        for s in self.states:
            base = _observed(s)
            self._transitions[(s, "do_nothing")] = base
            for action, spec in ACTIONS.items():
                if action == "do_nothing":
                    continue
                shifted: dict[tuple[str, str], float] = {}
                for (m, d), p in base.items():
                    m_up = MATURITY_BANDS[min(MATURITY_BANDS.index(m) + 1, 2)]
                    for target, q in ((m_up, 0.6), (m, 0.4)):
                        shifted[(target, d)] = shifted.get((target, d), 0.0) + p * q
                # Halve drifting persistence: move half of drifting mass to calm.
                final: dict[tuple[str, str], float] = {}
                for (m, d), p in shifted.items():
                    if d == "drifting":
                        final[(m, "calm")] = final.get((m, "calm"), 0.0) + p * 0.5
                        final[(m, "drifting")] = final.get((m, "drifting"), 0.0) + p * 0.5
                    else:
                        final[(m, d)] = final.get((m, d), 0.0) + p
                self._transitions[(s, action)] = final

        self._value_iteration()
        return self

    def _value_iteration(self) -> None:
        V = {s: 0.0 for s in self.states}
        self.sweep_history = []
        for sweep in range(self.max_sweeps):
            delta = 0.0
            new_V: dict[tuple[str, str], float] = {}
            policy: dict[tuple[str, str], str] = {}
            for s in self.states:
                best_action, best_q = None, -np.inf
                for action, spec in ACTIONS.items():
                    q = self._rewards[s] - spec["cost"] + self.gamma * sum(
                        p * V[t] for t, p in self._transitions[(s, action)].items()
                    )
                    if q > best_q:
                        best_action, best_q = action, q
                new_V[s], policy[s] = best_q, best_action
                delta = max(delta, abs(new_V[s] - V[s]))
            V = new_V
            self.sweep_history.append(
                {"sweep": sweep, "delta": delta, "values": {f"{m}/{d}": round(v, 5) for (m, d), v in V.items()}}
            )
            if delta < self.theta:
                break
        self.values, self.policy = V, policy

    # -- interface -------------------------------------------------------------

    def policy_path(self, start: tuple[str, str], horizon: int = 6) -> list[dict]:
        """Greedy most-likely trajectory under the optimal policy."""
        path, state = [], start
        for step in range(horizon):
            action = self.policy[state]
            nxt = max(self._transitions[(state, action)].items(), key=lambda kv: kv[1])[0]
            path.append(
                {"step": step, "state": f"{state[0]}/{state[1]}", "action": action,
                 "value": round(self.values[state], 5), "next_state": f"{nxt[0]}/{nxt[1]}"}
            )
            if nxt == state and action == "do_nothing":
                break
            state = nxt
        return path

    def predict_overrun_proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Historical overrun distribution of each row's MDP state."""
        if self._band_edges is None:
            raise RuntimeError("fit first")
        rows = []
        for _, r in frame.iterrows():
            m = _band(float(r["maturity_global"]), self._band_edges)
            d = "drifting" if sum(int(r.get(c, 0) or 0) for c in _DRIFT_COLUMNS) > 0 else "calm"
            rows.append(self._state_overrun.get((m, d), {}))
        return pd.DataFrame(rows, index=frame.index).fillna(0.0)

    def explain(self) -> dict[str, Any]:
        return {
            "optimal_policy": {f"{m}/{d}": a for (m, d), a in self.policy.items()},
            "state_values": {f"{m}/{d}": round(v, 5) for (m, d), v in self.values.items()},
            "n_sweeps_to_convergence": len(self.sweep_history),
            "example_path_from_low_drifting": self.policy_path(("low", "drifting")),
            "note": (
                "Transitions are estimated from observational history; the "
                "'optimal' policy is only as causal as those transitions. "
                "It recommends, but cannot prove, intervention effects."
            ),
        }
