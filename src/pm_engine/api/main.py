"""FastAPI service exposing the multi-paradigm engine.

Every mutating endpoint (fit, evidence, intervention) is committed to the
Git audit log. Run with:
    uvicorn pm_engine.api.main:app --reload
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from pm_engine.audit import AuditLog
from pm_engine.agents import ElicitationAgent, NarratorAgent, ObserverAgent
from pm_engine.comparison import run_comparison
from pm_engine.ingestion import parse_trace_lines
from pm_engine.models import (
    CausalOverrunModel,
    MaturityMDP,
    PMMaturityModel,
    SupervisedOverrunModel,
    TopologyProfiler,
)
from pm_engine.models.base import CounterfactualNotSupported
from pm_engine.schemas import UnifiedProjectState
from pm_engine.synthetic_data import generate

app = FastAPI(title="PM Maturity Engine", version="0.1.0")

AUDIT_ROOT = Path(__file__).resolve().parents[3] / "audit"


class EngineState:
    """In-process singleton: data, fitted models, audit log."""

    def __init__(self) -> None:
        self.frame: pd.DataFrame | None = None
        self.models: dict[str, PMMaturityModel] = {}
        self.audit = AuditLog(AUDIT_ROOT)
        self.states: list[UnifiedProjectState] = []


ENGINE = EngineState()

_MODEL_FACTORIES = {
    "supervised": SupervisedOverrunModel,
    "unsupervised": TopologyProfiler,
    "reinforcement": MaturityMDP,
    "causal": lambda: CausalOverrunModel(learn_from_data=True),
}


def _require_frame() -> pd.DataFrame:
    if ENGINE.frame is None:
        raise HTTPException(409, "no data loaded; POST /ingest/synthetic or /ingest/states first")
    return ENGINE.frame


def _require_model(name: str) -> PMMaturityModel:
    if name not in _MODEL_FACTORIES:
        raise HTTPException(404, f"unknown model '{name}'; choose from {sorted(_MODEL_FACTORIES)}")
    if name not in ENGINE.models:
        raise HTTPException(409, f"model '{name}' not fitted; POST /models/{name}/fit first")
    return ENGINE.models[name]


# -- ingestion ----------------------------------------------------------------

class SyntheticRequest(BaseModel):
    n_projects: int = 15
    n_months: int = 48
    seed: int = 42


@app.post("/ingest/synthetic")
def ingest_synthetic(req: SyntheticRequest) -> dict:
    ds = generate(req.n_projects, req.n_months, req.seed)
    ENGINE.frame = ds.frame
    ENGINE.audit.record("ingest_synthetic", req.model_dump())
    return {"rows": len(ds.frame), "columns": list(ds.frame.columns), "traces": len(ds.traces)}


@app.post("/ingest/states")
def ingest_states(states: list[UnifiedProjectState]) -> dict:
    from pm_engine.ingestion import states_to_frame

    ENGINE.states = states
    ENGINE.frame = states_to_frame(states)
    ENGINE.audit.record("ingest_states", {"n_states": len(states)})
    return {"rows": len(ENGINE.frame)}


@app.get("/state")
def state() -> dict:
    return {
        "data_loaded": ENGINE.frame is not None,
        "rows": len(ENGINE.frame) if ENGINE.frame is not None else 0,
        "fitted_models": sorted(ENGINE.models),
    }


# -- models -------------------------------------------------------------------

@app.post("/models/{name}/fit")
def fit_model(name: str) -> dict:
    if name not in _MODEL_FACTORIES:
        raise HTTPException(404, f"unknown model '{name}'")
    frame = _require_frame()
    with ENGINE.audit.mutation("model_fit", {"model": name}) as record:
        model = _MODEL_FACTORIES[name]()
        model.fit(frame)
        ENGINE.models[name] = model
        record["paradigm"] = model.paradigm
    return {"fitted": name, "paradigm": ENGINE.models[name].paradigm}


@app.get("/models/{name}/explain")
def explain_model(name: str) -> dict:
    return _require_model(name).explain()


@app.post("/models/{name}/predict")
def predict(name: str, rows: list[dict]) -> list[dict]:
    model = _require_model(name)
    frame = pd.DataFrame(rows)
    return model.predict_overrun_proba(frame).to_dict(orient="records")


# -- causal-only operations -----------------------------------------------------

class InterventionRequest(BaseModel):
    interventions: dict[str, Any]


@app.post("/models/{name}/intervene")
def intervene(name: str, req: InterventionRequest) -> dict:
    model = _require_model(name)
    try:
        with ENGINE.audit.mutation("intervention", req.model_dump()) as record:
            result = model.intervene(req.interventions)
            record["result"] = result
    except CounterfactualNotSupported as exc:
        raise HTTPException(422, str(exc))
    result["narrative"] = NarratorAgent().narrate_counterfactual(result)
    return result


class EvidenceRequest(BaseModel):
    project_id: str
    trace_lines: list[str]


@app.post("/causal/evidence")
def inject_evidence(req: EvidenceRequest) -> dict:
    model = _require_model("causal")
    traces = parse_trace_lines(req.project_id, req.trace_lines)
    observer = ObserverAgent()
    matrix = observer.observe(req.project_id, traces)
    if matrix is None:
        return {"detail": "no drift evidence detected in traces", "posterior": model.service.marginal()}
    with ENGINE.audit.mutation("evidence_injection", {"project_id": req.project_id}) as record:
        posterior = model.inject_evidence(matrix)
        record["evidence"] = [r.model_dump() for r in matrix.rows]
        record["posterior"] = posterior
    return {
        "evidence": {r.node: r.distribution for r in matrix.rows},
        "posterior": posterior,
        "narrative": NarratorAgent().narrate_posterior(posterior, f"Project {req.project_id}"),
    }


@app.post("/causal/elicit")
def elicit(post_mortem: dict) -> dict:
    agent = ElicitationAgent()
    result = agent.elicit(post_mortem.get("text", ""))
    ENGINE.audit.record("elicitation", result.model_dump())
    return result.model_dump()


# -- comparison & audit ---------------------------------------------------------

@app.post("/compare")
def compare() -> dict:
    frame = _require_frame()
    report = run_comparison(frame)
    ENGINE.audit.record("comparison", {"table": report.to_frame().to_dict(orient="records")})
    return {
        "table": report.to_frame().to_dict(orient="records"),
        "ground_truth_interventional": report.ground_truth_interventional,
        "conclusion": report.conclusion,
    }


@app.get("/audit/history")
def audit_history(limit: int = 50) -> list[dict]:
    return ENGINE.audit.history(limit)
