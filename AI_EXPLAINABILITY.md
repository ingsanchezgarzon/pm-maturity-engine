# AI Explainability — pm-maturity-engine

> Plain-language guide to every AI component in this project. Updated 2026-07-08.

## TL;DR

This project takes messy project-management data (maturity scores, cost/schedule KPIs, post-mortem text) and asks four *different kinds* of AI/statistics to predict or explain cost overruns. Three of them — a classifier, a clustering model, and a reinforcement-learning planner — are good at finding patterns in data that already happened, but none of them can honestly answer "what would happen *if* we raised this team's maturity level?" The fourth, a **causal Bayesian network**, can — because it was built to represent cause-and-effect structure, not just correlation, and it can simulate an intervention (`do()`) by literally cutting the graph and forcing a value. Two small Claude-based agents help get real-world text (traces, post-mortems) into this system safely, and a third agent narrates results in plain English with a hard guardrail so it can never invent a number that isn't already in the math.

## AI components map

| Component | What it does (plain words) | Technique | Where in code |
|---|---|---|---|
| Supervised model | Predicts probability of cost overrun from maturity/KPI features | Logistic regression + gradient boosting, best picked by log-loss | [supervised.py](src/pm_engine/models/supervised.py) |
| Unsupervised model | Groups projects into 3 "maturity topologies" (e.g. "Chaotic Agile") | K-Means clustering | [unsupervised.py](src/pm_engine/models/unsupervised.py) |
| Reinforcement model | Learns which maturity-improvement action to take next | Tabular value iteration (MDP) | [reinforcement.py](src/pm_engine/models/reinforcement.py) |
| Causal model | Answers "what if we forced maturity to level X?" | Bayesian network + do-calculus, structure via NOTEARS/NOTEARS-MLP | [causal/network.py](src/pm_engine/models/causal/network.py), [causal/inference.py](src/pm_engine/models/causal/inference.py) |
| Comparison harness | Runs all four head-to-head, including a counterfactual-only challenge | Scripted evaluation vs. synthetic ground truth | [comparison.py](src/pm_engine/comparison.py) |
| Observer agent | Turns free-text project traces into "soft evidence" about drift factors | Claude (claude-sonnet-5) + keyword rules + noisy-OR combination | [agents/observer.py](src/pm_engine/agents/observer.py) |
| Elicitation agent | Turns post-mortem text into candidate cause→effect edges | Claude (claude-fable-5), strict JSON schema output | [agents/elicitation.py](src/pm_engine/agents/elicitation.py) |
| Narrator agent | Explains results in plain English, never inventing numbers | Claude (claude-fable-5) + regex numeric guardrail | [agents/narrator.py](src/pm_engine/agents/narrator.py) |
| Synthetic data generator | Creates fake-but-causally-consistent project data as ground truth | Forward sampling from a known DAG | [synthetic_data.py](src/pm_engine/synthetic_data.py) |

## How a request flows

A typical run (e.g. `comparison.py`'s head-to-head, or the Streamlit dashboard) goes like this:

```mermaid
flowchart TD
    A[Raw traces / post-mortems / KPI data] --> B[Observer Agent<br/>claude-sonnet-5]
    A --> C[Elicitation Agent<br/>claude-fable-5]
    B -->|soft evidence matrix| D[Unified tabular state layer]
    C -->|candidate DAG edges| D
    D --> E1[Supervised model]
    D --> E2[Unsupervised model]
    D --> E3[Reinforcement model]
    D --> E4[Causal Bayesian network]
    E1 & E2 & E3 -->|refuse do| F[comparison.py]
    E4 -->|answers do| F
    F -->|scored vs synthetic ground truth| G[Comparison report]
    G --> H[Narrator Agent<br/>claude-fable-5 + numeric guardrail]
    H --> I[Streamlit dashboard / FastAPI / audit log]
```

1. Text traces and post-mortems are read by two small Claude-backed agents (Observer, Elicitation), which never overwrite hard facts — they only add probabilistic evidence and *candidate* graph edges a human/expert structure can accept or reject.
2. Everything lands in one shared tabular layer (Pydantic-validated — see [schemas.py](src/pm_engine/schemas.py)).
3. Four independent models are fit on the same data ([comparison.py:110-115](src/pm_engine/comparison.py)).
4. Each is asked the *same* counterfactual question — "if we forced maturity to level 5, what's P(cost overrun)?" Three raise an exception on purpose; one answers.
5. The causal model's answer is scored against a synthetic data generator's true interventional distribution — the one case in this repo where we actually *know* the right answer, because we built the data-generating process ourselves.
6. The Narrator agent turns the winning numbers into a paragraph, but is only allowed to say numbers that appear somewhere in the math it was handed.

## Concepts used in this project

### What is supervised learning (here: overrun classification)?

**Analogy:** Like a doctor who has seen thousands of patient charts and learned "these symptoms tend to go with this diagnosis" — but has never run an experiment, so can't say what happens if you *change* a symptom.

**Mechanism:** Two sklearn pipelines (logistic regression, gradient boosting) are trained on `FEATURE_COLUMNS` to predict `overrun_class` ([base.py:16-28](src/pm_engine/models/base.py)); the one with lower held-out log-loss is kept ([supervised.py:65](src/pm_engine/models/supervised.py)). It also reports `permutation_importance` — how much shuffling a feature hurts accuracy — which tells you what's *predictive*, not what's *causal*.

**How this project uses it:** `SupervisedOverrunModel.explain()` ([supervised.py:90](src/pm_engine/models/supervised.py)) explicitly warns the importances are associational. Calling `.intervene(...)` on it raises `CounterfactualNotSupported` by design ([base.py:59](src/pm_engine/models/base.py)) — this refusal is the whole point of the thesis argument, not a missing feature.

**Misconception:** ❌ "High feature importance means changing that feature changes the outcome." ✅ It only means the feature is a good *predictor* — it could be a downstream symptom, a confounded proxy, or a shortcut the model found, not a lever you can pull.

### What is unsupervised learning (here: K-Means topology profiling)?

**Analogy:** Sorting a pile of mixed socks into 3 bins by similarity, without ever being told what "matching" means — the algorithm just finds the 3 natural groupings.

**Mechanism:** `KMeans(n_clusters=3)` groups standardized project features into clusters, which are then ranked by average maturity into human-readable labels: `["Chaotic Agile", "Bureaucratic Rigid", "Optimized Resilient"]` ([unsupervised.py:26,49](src/pm_engine/models/unsupervised.py)).

**How this project uses it:** `TopologyProfiler.assign()` reports which topology a project resembles plus a distance-based "drift" score. `explain()` states plainly that cluster membership "has no interventional semantics" ([unsupervised.py:101](src/pm_engine/models/unsupervised.py)) — knowing which bucket a project is in doesn't tell you how to move it to a better one.

**Misconception:** ❌ "The cluster labels are causes of overrun." ✅ They're just a compression of similarity — useful for description/triage, not for planning an intervention.

### What is reinforcement learning (here: value iteration over an MDP)?

**Analogy:** Like planning your commute route by trying every combination of streets in a map you already fully know, and remembering which route was fastest — that's *value iteration*, the simplest form of RL when the whole environment model is known upfront (no trial-and-error needed).

**Mechanism:** States = `(maturity_band, drift_level)` bins ([reinforcement.py:29-30, 43-48](src/pm_engine/models/reinforcement.py)); actions are maturity-improvement moves with a cost ([reinforcement.py:32-38](src/pm_engine/models/reinforcement.py)); the reward for being in a state is the *negative variance* of historical overrun ratio there, minus the action's cost. The Bellman update:
```python
q = self._rewards[s] - spec["cost"] + self.gamma * sum(
    p * V[t] for t, p in self._transitions[(s, action)].items()
)
```
([reinforcement.py:133-140](src/pm_engine/models/reinforcement.py)) is run repeatedly (`_value_iteration`) until the value estimates stop changing. `policy_path()` then walks the greedy best action from any starting state.

**How this project uses it:** `MaturityMDP.explain()` states the "didactic caveat" that the transition probabilities are purely observational (estimated from historical data, not experiments), so "the policy inherits every confounder" ([reinforcement.py:178](src/pm_engine/models/reinforcement.py)) — if bad projects also happened to skip a certain maturity action for unrelated reasons, the MDP will wrongly learn to avoid that action.

**Misconception:** ❌ "RL discovered the best strategy by experimenting in the real world." ✅ Here it's planning over a *model* built from historical (observational) data — it never intervenes to test its assumptions, so it can still be fooled by confounding.

### What is a causal Bayesian network + do-calculus (the thesis's central claim)?

**Analogy:** Correlational models are like reading tea leaves — noticing that houses with smoke detectors have fewer fires, and concluding smoke detectors *cause* safety. A causal model is like actually testing it: physically forcing a house to have a smoke detector installed (regardless of anything else) and watching what happens next — that's what "do()" means.

**Mechanism:** A directed acyclic graph (DAG) encodes cause→effect edges across four semantic layers — invariant inputs → drift factors (D1-D12) → drift categories → cost-overrun outcome ([causal/structure.py:33-38](src/pm_engine/models/causal/structure.py)). Edges are either hand-specified by domain experts (`expert_structure()`) or learned from data with **NOTEARS** (linear: [structure.py:78-85](src/pm_engine/models/causal/structure.py)) or **NOTEARS-MLP** (nonlinear, PyTorch-backed, for saturating/threshold effects: [neuralx.py:19-34](src/pm_engine/models/causal/neuralx.py)). The network is fit as a Bayesian network — conditional probability tables per node — via `causalnex.network.BayesianNetwork.fit_cpds(..., method="BayesianEstimator", bayes_prior="K2")` ([network.py:75-76](src/pm_engine/models/causal/network.py)).

The key trick, `do()`: `CausalInferenceService.intervene()` calls `engine.do_intervention(node, ...)`, computes the marginal distribution of the outcome under that forced state, then calls `reset_do(node)` in a `finally` block to restore the graph ([causal/inference.py:80](src/pm_engine/models/causal/inference.py)). This is literally *graph surgery*: temporarily deleting all incoming edges to a node and clamping its value, which is mathematically different from just filtering/conditioning on that value.

**How this project uses it:** `counterfactual()` ([inference.py:88-105](src/pm_engine/models/causal/inference.py)) computes a baseline marginal, applies the intervention, and reports the delta per outcome class. `comparison.py` then compares this delta against the *true* interventional distribution from the synthetic generator (see next section) — an L1 error:
```python
cf_error = sum(abs(intervened.get(c,0) - ground_truth.get(c,0)) for c in CLASSES)
```
([comparison.py:127-137](src/pm_engine/comparison.py)). The other three models instead raise `CounterfactualNotSupported`, which the harness records as a refusal string rather than a number.

**Misconception:** ❌ "Conditioning on a variable (filtering the data to rows where maturity=5) is the same as intervening on it." ✅ They can give very different answers whenever there's a confounder — a variable that affects both maturity *and* the outcome through some other path. `do()` cuts that back-door path; filtering does not.

### What is NOTEARS / NOTEARS-MLP (structure learning)?

**Analogy:** Instead of an expert drawing the causal map from experience, NOTEARS looks at a spreadsheet of numbers and tries to guess which columns influence which — like inferring the plumbing of a house purely from watching which taps make which sounds change, using an optimization that penalizes "cyclic" (self-contradictory) explanations.

**Mechanism:** NOTEARS turns "find the best DAG" into a continuous optimization problem with a smooth constraint that forces the graph to have no cycles, instead of the classical (much harder) combinatorial search. `learn_structure()` calls `causalnex.structure.notears.from_pandas(numeric, w_threshold=0.15, max_iter=100)` ([structure.py:85](src/pm_engine/models/causal/structure.py)) for linear relationships; `learn_structure_neural()` uses a small MLP-backed variant (`hidden_layer_units=[8]`) for nonlinear effects ([neuralx.py:28-34](src/pm_engine/models/causal/neuralx.py)).

**How this project uses it:** The learned graph is compared edge-by-edge against the expert-authored DAG and the synthetic generator's true DAG via `edge_agreement()` ([structure.py:90](src/pm_engine/models/causal/structure.py)) — precision/recall/reversed/spurious/missed edges. This is a sanity check on whether pure data-driven structure learning can rediscover what domain experts (and the known generator) already encoded.

**Misconception:** ❌ "NOTEARS proves causality from data alone." ✅ Structure learning from observational data can suggest plausible DAGs but cannot, by itself, guarantee the true causal direction — this project treats its output as a hypothesis to check against the expert DAG and thesis rules, not ground truth.

### What are the Claude-based agents doing (Observer, Elicitation, Narrator)?

**Analogy:** Think of three assistants reading a project's diary. The Observer skims for warning phrases and rates "how worried should I be," never saying "definitely yes/no." The Elicitation assistant reads a post-incident report and proposes "maybe A caused B" as a hypothesis card, never inserting it directly into the model. The Narrator writes the executive summary but is followed by a fact-checker who deletes the report if it contains any number not already proven by the math.

**Mechanism:**
- **Observer** ([agents/observer.py](src/pm_engine/agents/observer.py)), model `claude-sonnet-5` (line 43): keyword rules map trace phrases (e.g. "silo" → drift factor D2, confidence 0.85) to belief updates, combined across multiple sightings using **noisy-OR**: `belief = 1 - (1-prior)*(1-confidence)` (line 64), capped below 1.0 so it can never claim certainty. This feeds `inject_soft_evidence()` on the causal inference service — evidence is a probability distribution, never a hard 0/1 fact.
- **Elicitation** ([agents/elicitation.py](src/pm_engine/agents/elicitation.py)), model `claude-fable-5` (line 67): system prompt restricts it to propose edges *only* among a whitelisted node set and return strict JSON (`ElicitationResult`, `extra="forbid"`, priors validated to sum to 1). `apply_to_structure()` (line 78) re-checks node whitelist, semantic-layer direction, and acyclicity before any edge is merged — the model's output is never trusted blindly.
- **Narrator** ([agents/narrator.py](src/pm_engine/agents/narrator.py)), model `claude-fable-5` (line 60): `_collect_numbers()` (line 25) walks the actual structural-math result (baseline/intervened/delta numbers) and records every value in several roundings. After generating a narrative, `verify_narrative()` (line 47) regex-extracts every numeral in the text and raises `NarrativeGuardrailError` if any numeral isn't in that allow-list — a purely code-based hallucination check, not a prompt instruction.

**How this project uses them:** All three use a `MockBackend` (deterministic, keyword-based) by default so tests and demos run without API calls or cost; a real `anthropic.Anthropic()` client is sketched but commented out in [agents/base.py:40-56](src/pm_engine/agents/base.py) as a documented drop-in.

**Misconception:** ❌ "The Narrator's guardrail is a prompt asking it nicely not to make up numbers." ✅ It's an independent regex + set-membership check run *after* generation — the LLM output is verified in code, not trusted.

### What is the synthetic data generator (the project's "ground truth")?

**Analogy:** To grade a student's answer to "what would happen if X," you need to already know the true answer — which is only possible if you built the world yourself. This project builds a small toy universe with a known cause-effect map, then samples fake project histories from it, so it can later check the causal model's `do()` answers against the *actual* right answer.

**Mechanism:** `ground_truth_edges()` ([synthetic_data.py:103](src/pm_engine/synthetic_data.py)) defines the true generator DAG. `generate()` ([synthetic_data.py:130](src/pm_engine/synthetic_data.py)) samples projects using cumulative avoidance weights per maturity level (Table 5.3 from the thesis: level 1 → 5% chance of avoiding drift, level 5 → 100%), and supports a `maturity_intervention` parameter that overrides the sampled maturity value — literally graph surgery at the data-generation level, mirroring `do()`. `interventional_overrun_distribution()` ([synthetic_data.py:209](src/pm_engine/synthetic_data.py)) reruns generation under a forced intervention and returns the empirical outcome distribution.

**How this project uses it:** This is the oracle `comparison.py` scores the causal model's counterfactual answer against — the one place in the repo where the "right answer" to a `do()` question is actually known, because the code that generated the data and the code that's asked to infer causal structure from it are provably the same causal process.

**Misconception:** ❌ "The synthetic ground truth is just another prediction to compare against." ✅ It's definitionally correct for this dataset — it's the process that *created* the data, not a competing guess.

## What the AI is NOT doing

- No model in this repo learns or updates weights at request time — training happens once per `fit()` call (called in `comparison.py` or the dashboard/API), not per query.
- The Claude agents default to a deterministic `MockBackend` — no real API calls, no cost, no non-determinism unless the optional `anthropic` client is wired in (see [agents/base.py](src/pm_engine/agents/base.py)).
- The Observer agent never asserts hard facts — every trace it reads becomes a probability, capped below certainty (noisy-OR, capped at 0.99).
- The Elicitation agent's proposed edges are *never* auto-merged into the causal graph without passing whitelist/acyclicity/layer checks in `apply_to_structure()`.
- The three non-causal models are architecturally forbidden from answering "what if" questions — `intervene()` raises `CounterfactualNotSupported` by default ([base.py:59](src/pm_engine/models/base.py)); this is intentional, not a missing feature.
- NOTEARS/NOTEARS-MLP structure learning does not prove causality — its output is checked against an expert DAG and, in the synthetic-data experiments, against the truly known generator DAG.

## Costs, limits, and failure modes

- The only components that could incur real API cost are the three Claude-backed agents, and only if the optional `anthropic` extra (`pip install .[llm]`) is installed and `AnthropicBackend` is wired in instead of `MockBackend` ([agents/base.py:40-56](src/pm_engine/agents/base.py)) — by default this repo runs entirely offline/free.
- `NarrativeGuardrailError` ([narrator.py:21](src/pm_engine/agents/narrator.py)) is the main failure mode surfaced to callers: if a narrative contains any number not traceable to the underlying math, generation is rejected rather than silently shown.
- `ValueError` from `validate_semantic_layers()` / `validate_structure_rules()` ([causal/network.py](src/pm_engine/models/causal/network.py)) is a deliberate hard stop if learned or elicited structure violates the thesis's DAG rules (layer ordering, ≤5 parents, single sink) — this is enforcement, not a bug.
- `CounterfactualNotSupported` is the expected, by-design failure mode for the supervised/unsupervised/RL models when asked to intervene — `comparison.py` treats this as data (a refusal), not an error to fix.

## Glossary

- **Do-calculus / `do()`** — Judea Pearl's notation for an *intervention*: forcing a variable to a value by graph surgery (deleting its parents), as opposed to conditioning/filtering on it.
- **Counterfactual** — "What would have happened under different circumstances" — a causal question, not answerable from correlation alone.
- **DAG** — Directed Acyclic Graph; a network of arrows with no loops, used to encode cause→effect structure.
- **NOTEARS** — "Non-combinatorial Optimization via Trace Exponential and Augmented lagRangian for Structure learning" — an algorithm that learns a DAG from data via continuous optimization instead of exhaustive search.
- **NOTEARS-MLP ("NeuralX")** — a nonlinear variant of NOTEARS using a small neural network (MLP = Multi-Layer Perceptron) to capture non-linear cause-effect relationships.
- **Bayesian network** — a DAG plus a conditional probability table per node, together defining a full joint probability distribution.
- **CPD** — Conditional Probability Distribution/Table; the "if parent states are X, then this node's states have these probabilities" table at each node.
- **MDP** — Markov Decision Process; a formalism of states, actions, transition probabilities, and rewards used in reinforcement learning.
- **Value iteration** — an RL algorithm that repeatedly updates the estimated value of each state until it stabilizes, assuming the environment's dynamics are already known.
- **Noisy-OR** — a way to combine multiple independent pieces of weak evidence into one belief without letting it reach total certainty.
- **Permutation importance** — a measure of how much a model's accuracy drops when one feature's values are shuffled; indicates predictive, not causal, importance.
- **Confounder** — a hidden variable that influences both the presumed cause and the effect, creating a correlation that isn't causation.
- **RCI** — Responsibility Coherence Index; 1 minus the Jaccard similarity between declared RACI roles and observed activity (see [schemas.py](src/pm_engine/schemas.py)).

## Learn more

- **Causality / do-calculus:** Judea Pearl, *The Book of Why* (accessible intro); [Pearl's causal inference primer (PDF)](https://ftp.cs.ucla.edu/pub/stat_ser/r350.pdf).
- **NOTEARS:** Zheng et al., ["DAGs with NO TEARS"](https://arxiv.org/abs/1803.01422) (original paper); [CausalNex documentation](https://causalnex.readthedocs.io/).
- **Bayesian networks:** [pgmpy / CausalNex tutorials on Bayesian network fitting and inference](https://causalnex.readthedocs.io/en/latest/03_tutorial/03_tutorial.html).
- **Reinforcement learning / value iteration:** Sutton & Barto, *Reinforcement Learning: An Introduction* (free online), chapter on Dynamic Programming.
