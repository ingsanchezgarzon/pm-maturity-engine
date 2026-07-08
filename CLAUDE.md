# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A didactic, multi-paradigm project-management engine operationalizing Chapters 4-5 of a doctoral thesis
("Contribution to the definition and evaluation of project management maturity", F. Sánchez Garzón,
Université de Lorraine / Sopra Steria CIFRE). The thesis conclusion — that only Causal AI can answer
counterfactual questions (`do()`) while correlation-based ML cannot — is proven executably in
`src/pm_engine/comparison.py`: on every run, three paradigms (supervised, unsupervised, RL) refuse the
counterfactual by contract, while the causal Bayesian network answers it, scored against the synthetic
generator's interventional ground truth.

## Commands

```bash
# setup (Python 3.10 is pinned — CausalNex requirement)
uv venv --python 3.10 .venv
uv pip install --python .venv -e ".[dev]"

# run all tests (26 tests, ~3 min — NOTEARS structure learning + BN fitting are the slow parts)
.venv/Scripts/python -m pytest tests -q

# run a single test file / test
.venv/Scripts/python -m pytest tests/test_causal.py -q
.venv/Scripts/python -m pytest tests/test_causal.py::test_name -q

# dashboard (Streamlit cockpit)
.venv/Scripts/python -m streamlit run app/dashboard.py

# API (FastAPI)
.venv/Scripts/python -m uvicorn pm_engine.api.main:app --reload
```

**Windows DLL note:** `pm_engine/__init__.py` imports `torch` before `pandas` — CausalNex pins
`pandas<2`, whose wheel breaks torch's DLLs if pandas loads first. Any new entrypoint must import
`pm_engine` (or otherwise import torch) before importing pandas.

## Architecture

Data flows through five modules, mapped 1:1 to thesis chapters:

1. **Ingestion & invariants** (`schemas.py`, `ingestion/`, `transformation/`) — Pydantic strict contracts
   for maturity grids (1-5 scale), EVM/CPI/SPI KPIs, traces, and transformation invariants (RCI via
   Jaccard, drift Δ, inertia). Two agents also feed this layer: an Observer agent (`agents/observer.py`,
   claude-sonnet-5) turns text traces into confidence matrices (never hard 0/1), and an Elicitation agent
   (`agents/elicitation.py`, claude-fable-5) turns post-mortems into candidate DAG edges + priors.
   Everything lands in a unified tabular state layer.

2. **Four competing model paradigms** (`models/`), all implementing the `PMMaturityModel` interface
   (`models/base.py`):
   - `models/supervised.py` — sklearn pipelines predicting P(cost overrun)
   - `models/unsupervised.py` — K-Means maturity topologies
   - `models/reinforcement.py` — value-iteration MDP
   - `models/causal/` — CausalNex-based causal Bayesian network:
     - `network.py` — expert DAG (Ch. 5) + Ch. 4 rule enforcement (raises `ValueError`): edges must
       advance exactly one semantic layer, ≤5 parents per node, single sink node
     - `structure.py` — NOTEARS structure learning
     - `neuralx.py` — NOTEARS-MLP ("NeuralX") nonlinear structure learning
     - `inference.py` — `CausalInferenceService`: BN fitting, queries, soft-evidence injection, do-calculus

   `comparison.py` (Module 2) runs all four paradigms head-to-head: accuracy/AUC/Brier, plus the
   counterfactual challenge only the causal model can answer.

3. **Agents** (`agents/`) — Elicitation, Observer, and a Narrator (`narrator.py`) with a hard numeric
   guardrail: every numeral it emits must exist in the structural math arrays it was given (no
   hallucinated numbers). Backends are deterministic mocks by default; real-SDK drop-in is documented in
   `agents/base.py`.

4. **`docs/ARCHITECTURE.md`** — full ASCII data-flow and sequence diagrams; read it before touching the
   evidence-injection round trip or the semantic-layer rules.

5. **Service layer** — `api/main.py` (FastAPI) and `app/dashboard.py` (Streamlit) are the two front ends.
   Every mutation (model fit, evidence injection, intervention) is written to `audit/` as a Markdown file
   via `audit.py` (GitPython), forming a human-readable audit trail alongside git history.

### Semantic layers enforced in the causal network (`models/causal/network.py`)

| Layer | Nodes | States |
|---|---|---|
| 0 — invariant inputs | maturity_social/contract/results/interface, rci, inertia | 1-5 |
| 1 — synthetic drift nodes | D1..D12 (thesis Table 5.2) | binary |
| 2 — drift categories | organizational / technical / structural | binary |
| 3 — target (single sink) | cost_overrun | 4 classes (<1%, 1-10%, 10-100%, ≥100%) |

Edges must advance exactly one layer; violating this, exceeding 5 parents, or adding a second sink raises
`ValueError` — this is intentional thesis-rule enforcement, not a bug to work around.

### Synthetic data as ground truth

`synthetic_data.py` generates data by sampling from the thesis DAG using Table 5.3's aggregation weights
(Lv1=5% … Lv5=100% cumulative P(Drift=False)). Because it's generated from a known causal structure, it
provides interventional ground truth that `comparison.py` uses to score the causal model's `do()` answers
— this is the mechanism that lets the whole project prove its central claim on every run.
