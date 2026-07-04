# PM Maturity Engine

A multi-paradigm, didactic project-management engine operationalizing
Chapters 4-5 of the doctoral thesis *"Contribution to the definition and
evaluation of project management maturity"* (F. Sánchez Garzón, Université
de Lorraine / Sopra Steria CIFRE): how project management maturity — with a
dedicated Business/Organizational Transformation module — causally drives
cost-overrun risk.

**The thesis conclusion, made executable:** correlation-based ML reflects
historical patterns; only Causal AI executes counterfactuals
(*"what if we change the organizational matrix tomorrow?"*) without new
training distributions. `pm_engine/comparison.py` proves this on every run:
three paradigms refuse the do() question by contract, the causal Bayesian
network answers it, and its answer is scored against the synthetic
generator's interventional ground truth.

## Quickstart (Python 3.10 — pinned by CausalNex)

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv -e ".[dev]"

# tests (26, ~3 min: NOTEARS + BN fitting are the slow parts)
.venv/Scripts/python -m pytest tests -q

# dashboard
.venv/Scripts/python -m streamlit run app/dashboard.py

# API
.venv/Scripts/python -m uvicorn pm_engine.api.main:app --reload
```

Note (Windows): `pm_engine/__init__.py` imports torch before pandas —
CausalNex pins pandas<2, whose wheel breaks torch's DLLs if loaded first.
Keep any new entrypoint importing `pm_engine` before pandas.

## Layout

| Path | Module | Content |
|---|---|---|
| `src/pm_engine/schemas.py` | 1 | Strict Pydantic contract: maturity grids, EVM KPIs, traces, transformation invariants (RCI, drift Δ, inertia), evidence matrices |
| `src/pm_engine/ingestion/`, `transformation/` | 1 | Parsers + invariant math (Jaccard-based RCI, etc.) |
| `src/pm_engine/models/` | 2 | `PMMaturityModel` interface + 4 engines: supervised (sklearn pipelines), unsupervised (K-Means topologies), RL (value-iteration MDP), causal (CausalNex) |
| `src/pm_engine/models/causal/` | 2 | Expert DAG (Ch. 5), NOTEARS + NOTEARS-MLP ("NeuralX") structure learning, Ch. 4 rule enforcement, do-calculus & soft evidence |
| `src/pm_engine/agents/` | 3 | Elicitation (claude-fable-5), Observer (claude-sonnet-5), Narrator with a hard numeric guardrail — deterministic mock backends, real-SDK drop-in documented in `agents/base.py` |
| `docs/ARCHITECTURE.md` | 4 | ASCII flow + sequence diagrams |
| `src/pm_engine/api/main.py`, `app/dashboard.py` | 5 | FastAPI service + Streamlit cockpit |
| `src/pm_engine/audit.py` | 5 | GitPython Markdown audit log — every fit/evidence/intervention becomes a commit under `audit/` |
| `src/pm_engine/synthetic_data.py` | — | Generator sampling from the thesis DAG (Table 5.3 aggregation weights), providing the interventional oracle |

## Thesis mapping

- **12 drift factors D1-D12** (Table 5.2) as binary synthetic nodes.
- **Aggregation weights** Lv1=5% … Lv5=100% cumulative P(Drift=False) (Table 5.3) drive the synthetic generator.
- **4-state target node** <1% / 1-10% / 10-100% / ≥100% (Table 5.9, AIC/BIC optimum).
- **Ch. 4 BN building rules** enforced as `ValueError`s: semantic layering, ≤5 parents, few states, synthetic nodes, single target sink.
