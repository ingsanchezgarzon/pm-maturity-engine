# MODULE 4 — Architectural Flow & Interaction Diagram

## Information flow

```
                       ┌──────────────────────────────────────────────────────┐
                       │            HETEROGENEOUS RAW ARTIFACTS               │
                       │  maturity grids (1-5) · EVM/CPI/SPI timeseries ·     │
                       │  status reports · git commits · Slack/Teams traces · │
                       │  public post-mortems of failed transformations       │
                       └───────┬──────────────────┬─────────────────┬─────────┘
                               │                  │                 │
                     structured artifacts    plain-text traces   post-mortems
                               │                  │                 │
                               ▼                  ▼                 ▼
                 ┌───────────────────┐   ┌────────────────┐  ┌────────────────────┐
   MODULE 1      │ Pydantic strict   │   │ OBSERVER AGENT │  │ ELICITATION AGENT  │
                 │ ingestion contract│   │ claude-sonnet-5│  │ claude-fable-5     │
                 │ + transformation  │   │ traces →       │  │ post-mortems →     │
                 │ invariants        │   │ confidence     │  │ candidate edges +  │
                 │ (RCI, drift Δ,    │   │ matrices       │  │ prior distributions│
                 │  inertia)         │   │ (never 0/1)    │  │ (validated JSON)   │
                 └─────────┬─────────┘   └───────┬────────┘  └─────────┬──────────┘
                           │                     │                     │
                           ▼                     │  evidence           │ DAG edits
                 ┌───────────────────┐           │  probabilities      │ (whitelist +
                 │ UNIFIED STATE     │           │                     │  layer + DAG
                 │ LAYER (tabular)   │           ▼                     ▼  validation)
                 └─────────┬─────────┘   ┌──────────────────────────────────────┐
                           │             │  CAUSALNEX INFERENCE ENGINE          │
          ┌────────────────┼──────────┐  │  StructureModel (expert ∪ NOTEARS ∪  │
          │                │          │  │  NOTEARS-MLP 'NeuralX') → discretize │
          ▼                ▼          ▼  │  → BayesianNetwork CPDs → queries,   │
   ┌────────────┐  ┌────────────┐  ┌────┤  soft evidence, do-interventions     │
   │ SUPERVISED │  │UNSUPERVISED│  │ RL │└──────────────┬───────────────────────┘
   │ P(overrun) │  │ K-Means    │  │MDP │               │
   │ classifier │  │ topologies │  │ VI │               │
   └─────┬──────┘  └─────┬──────┘  └─┬──┘               │
         │               │           │                  │
         └───────────────┴─────┬─────┴──────────────────┘
                               ▼
              ┌─────────────────────────────────┐
   MODULE 2   │ MULTI-MODEL COMPARATIVE         │
              │ EVALUATION (comparison.py)      │
              │ · accuracy / AUC / Brier        │
              │ · counterfactual challenge:     │
              │   only causal answers do(·)     │
              └───────────────┬─────────────────┘
                              │ posteriors, counterfactuals, policies
                              ▼
              ┌─────────────────────────────────┐
              │ NARRATOR AGENT (guardrailed:    │
              │ every numeral must exist in the │
              │ structural math arrays)         │
              └───────────────┬─────────────────┘
                              ▼
        ┌──────────────────────────────────────────────┐
        │ STREAMLIT DASHBOARD  ·  FASTAPI SERVICE      │
        │        │ every mutation │                    │
        │        ▼                ▼                    │
        │   GIT AUDIT LOG (Markdown commits, audit/)   │
        └──────────────────────────────────────────────┘
```

## Sequence: evidence injection round-trip

```
Trace log ─▶ ObserverAgent.observe()
               │ keyword/LLM classification, noisy-OR corroboration
               ▼
          EvidenceConfidenceMatrix (Pydantic-validated, rows sum to 1)
               │
               ▼
          CausalInferenceService.inject_soft_evidence()
               │ marginalizes hard-evidence queries over the confidence
               │ distribution (factored across nodes)
               ▼
          updated P(cost_overrun) ─▶ NarratorAgent (guardrail) ─▶ UI
               │
               └─▶ AuditLog.mutation("evidence_injection") ─▶ git commit
```

## Semantic layers (Ch. 4 rules, enforced in code)

| Layer | Nodes | States |
|---|---|---|
| 0 — invariant inputs | maturity_social/contract/results/interface, rci, inertia | 1-5 |
| 1 — synthetic drift nodes | D1..D12 (Table 5.2) | binary |
| 2 — drift categories | organizational / technical / structural | binary |
| 3 — target (single sink) | cost_overrun | 4 classes (<1%, 1-10%, 10-100%, ≥100%) |

Rules enforced with `ValueError` in `models/causal/network.py`:
edges advance exactly one layer; ≤5 parents per node; single sink.
