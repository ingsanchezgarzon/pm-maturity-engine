"""Multi-Paradigm Project Management Engine.

Operationalizes Chapters 4-5 of the doctoral thesis (F. Sánchez Garzón,
Université de Lorraine / Sopra Steria CIFRE): an Invariant-Based Maturity
Model (IB2M) feeding four ML/AI paradigms — supervised, unsupervised,
reinforcement learning, and a causal Bayesian network — to contrast how
each models the relationship between project management maturity and
cost-overrun risk.
"""

# CausalNex pins pandas<2, whose Windows wheel loads a DLL that breaks
# torch's c10.dll if pandas is imported first. Loading torch here, before
# any pandas import, keeps every entrypoint (API, dashboard, tests) safe.
import torch  # noqa: F401  (import-order constraint, see above)

__version__ = "0.1.0"
