"""Streamlit dashboard — the didactic cockpit.

Run:  streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pm_engine  # noqa: F401  (torch-before-pandas import order)

import networkx as nx
import pandas as pd
import streamlit as st

from pm_engine.agents import NarratorAgent, ObserverAgent
from pm_engine.audit import AuditLog
from pm_engine.comparison import run_comparison
from pm_engine.ingestion import parse_trace_lines
from pm_engine.models import CausalOverrunModel, MaturityMDP, TopologyProfiler
from pm_engine.models.causal.structure import LAYERS, expert_structure
from pm_engine.synthetic_data import generate

st.set_page_config(page_title="PM Maturity Engine", layout="wide")
st.title("Multi-Paradigm Project Management Engine")
st.caption(
    "Operationalizing thesis Ch. 4-5: how project management maturity causally "
    "drives cost-overrun risk — and why only Causal AI can answer 'what if?'"
)

AUDIT = AuditLog(Path(__file__).resolve().parents[1] / "audit")


@st.cache_data(show_spinner="Generating synthetic portfolio from the thesis DAG...")
def _data(n_projects: int, n_months: int, seed: int) -> pd.DataFrame:
    return generate(n_projects, n_months, seed).frame


@st.cache_resource(show_spinner="Fitting the causal Bayesian network...")
def _causal(n_projects: int, n_months: int, seed: int) -> CausalOverrunModel:
    model = CausalOverrunModel().fit(_data(n_projects, n_months, seed))
    AUDIT.record("model_fit", {"model": model.name, "ui": "dashboard"})
    return model


with st.sidebar:
    st.header("Synthetic portfolio")
    n_projects = st.slider("Projects", 5, 30, 15)
    n_months = st.slider("Months", 12, 60, 48)
    seed = st.number_input("Seed", value=42)

frame = _data(n_projects, n_months, int(seed))
tab_dag, tab_compare, tab_clusters, tab_rl, tab_cf, tab_evidence, tab_audit = st.tabs(
    ["Causal DAG", "4-Paradigm Comparison", "Topologies", "RL Policy", "Counterfactuals", "Evidence Injection", "Audit Log"]
)

# -- causal DAG -----------------------------------------------------------------

with tab_dag:
    st.subheader("Expert causal structure (thesis Ch. 5 hierarchy)")
    sm = expert_structure()
    pos = {}
    layer_nodes: dict[int, list[str]] = {}
    for node in sm.nodes:
        layer_nodes.setdefault(LAYERS[node], []).append(node)
    for layer, nodes in layer_nodes.items():
        for i, node in enumerate(sorted(nodes)):
            pos[node] = (layer * 3.0, -i * 1.2 + len(nodes) / 2)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 7))
    colors = {0: "#8ecae6", 1: "#ffb703", 2: "#fb8500", 3: "#d62828"}
    nx.draw_networkx(
        sm, pos=pos, ax=ax, arrows=True, with_labels=True, font_size=7,
        node_size=1400, node_color=[colors[LAYERS[n]] for n in sm.nodes], edge_color="#adb5bd",
    )
    ax.set_axis_off()
    ax.set_title("Invariant inputs → synthetic drift nodes (D1-D12) → drift categories → cost overrun")
    st.pyplot(fig)

# -- comparison -------------------------------------------------------------------

with tab_compare:
    st.subheader("One dataset, four paradigms")
    if st.button("Run comparative evaluation (fits all 4 engines)"):
        with st.spinner("Fitting supervised, unsupervised, RL, and causal engines..."):
            report = run_comparison(frame)
        AUDIT.record("comparison", {"table": report.to_frame().to_dict(orient="records")})
        st.dataframe(report.to_frame(), use_container_width=True)
        st.info(report.conclusion)
        with st.expander("Ground-truth interventional distribution (generator oracle)"):
            st.json(report.ground_truth_interventional)
        for r in report.reports:
            with st.expander(f"{r.paradigm}: {r.name} — explanation artifact"):
                st.json(r.explanation)

# -- clusters ---------------------------------------------------------------------

with tab_clusters:
    st.subheader("K-Means operational topologies")
    profiler = TopologyProfiler().fit(frame)
    assigned = profiler.assign(frame)
    merged = pd.concat([frame[["project_id", "maturity_global", "rci", "overrun_ratio"]], assigned], axis=1)
    st.metric("Global silhouette", f"{profiler.silhouette:.3f}")
    st.scatter_chart(merged, x="maturity_global", y="overrun_ratio", color="topology")
    st.caption("Centroid distance = operational drift from the topology's normal regime")
    st.dataframe(
        merged.groupby("topology")[["centroid_distance", "silhouette", "overrun_ratio"]].mean().round(3)
    )

# -- RL -----------------------------------------------------------------------------

with tab_rl:
    st.subheader("Value Iteration over the maturity MDP")
    mdp = MaturityMDP().fit(frame)
    explanation = mdp.explain()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Optimal policy**")
        st.json(explanation["optimal_policy"])
    with col2:
        st.markdown("**State values**")
        st.json(explanation["state_values"])
    st.markdown("**Convergence** (max value change per sweep)")
    st.line_chart(pd.DataFrame(mdp.sweep_history)[["delta"]])
    st.markdown("**Optimal policy path from (low maturity, drifting)**")
    path = mdp.policy_path(("low", "drifting"))
    st.dataframe(pd.DataFrame(path))
    st.caption(NarratorAgent().narrate_policy_path(path))

# -- counterfactuals -----------------------------------------------------------------

with tab_cf:
    st.subheader("Do-calculus: change the organizational matrix tomorrow")
    causal = _causal(n_projects, n_months, int(seed))
    cols = st.columns(4)
    interventions = {}
    for col, domain in zip(cols, ("social", "contract", "results", "interface")):
        with col:
            level = st.select_slider(f"do(maturity_{domain})", ["observed", 1, 2, 3, 4, 5], value="observed")
            if level != "observed":
                interventions[f"maturity_{domain}"] = {int(level): 1.0}
    if interventions:
        with AUDIT.mutation("intervention", {"interventions": str(interventions)}) as record:
            result = causal.intervene(interventions)
            record["result"] = result
        chart = pd.DataFrame({"baseline": result["baseline"], "intervened": result["intervened"]})
        st.bar_chart(chart)
        st.success(NarratorAgent().narrate_counterfactual(result))
    else:
        st.write("Move a slider to execute an intervention — no retraining, no new data needed.")

# -- evidence -------------------------------------------------------------------------

with tab_evidence:
    st.subheader("Observer Agent: traces → probabilistic evidence → updated P(overrun)")
    default_traces = (
        "2024-03-01T10:00:00 | chat | bob | teams working in silos again, interface spec unclear\n"
        "2024-03-08T09:00:00 | status_report | pmo | weekly report shows green but the yard is 3 weeks late\n"
        "2024-03-09T14:00:00 | git_commit | eve | fix: hotpatch scope creep, client assumed module X included"
    )
    raw = st.text_area("Trace log (timestamp | source | author | text)", default_traces, height=140)
    if st.button("Inject evidence"):
        causal = _causal(n_projects, n_months, int(seed))
        traces = parse_trace_lines("P01", raw.splitlines())
        matrix = ObserverAgent().observe("P01", traces)
        if matrix is None:
            st.warning("No drift evidence detected in these traces.")
        else:
            with AUDIT.mutation("evidence_injection", {"project_id": "P01"}) as record:
                posterior = causal.inject_evidence(matrix)
                record["evidence"] = [r.model_dump() for r in matrix.rows]
                record["posterior"] = posterior
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Extracted confidence matrix**")
                st.json({r.node: r.distribution for r in matrix.rows})
            with col2:
                st.markdown("**Updated P(cost overrun)**")
                st.bar_chart(pd.Series(posterior))
            st.success(NarratorAgent().narrate_posterior(posterior, "Project P01"))

# -- audit ---------------------------------------------------------------------------

with tab_audit:
    st.subheader("Git-committed audit trail")
    st.dataframe(pd.DataFrame(AUDIT.history(100)), use_container_width=True)
