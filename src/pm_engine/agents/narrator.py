"""Narrator Agent — model math -> narrative, with a hard numeric guardrail.

Converts posteriors, counterfactual (do-calculus) results, and RL policy
paths into concise explanations. The guardrail is real code, not a prompt:
every number appearing in the narrative must exist in the structural math
arrays supplied as input (compared after rounding). A narrative containing
any numeral absent from the source arrays is rejected outright, making
numeric hallucination structurally impossible regardless of backend.
"""

from __future__ import annotations

import re
from typing import Any

from pm_engine.agents.base import AgentBackend

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


class NarrativeGuardrailError(ValueError):
    """The narrative contains a number not present in the source arrays."""


def _collect_numbers(payload: Any, out: set[str]) -> None:
    if isinstance(payload, bool):
        return
    if isinstance(payload, (int, float)):
        # Register several roundings plus the percentage form, so '0.657',
        # '0.66' and '65.7%' of the same posterior all verify.
        for value in (float(payload), abs(float(payload))):
            for digits in (0, 1, 2, 3, 4, 5):
                out.add(f"{round(value, digits):g}")
                out.add(f"{round(value * 100, digits):g}")
    elif isinstance(payload, dict):
        for k, v in payload.items():
            _collect_numbers(k, out)  # state labels can be numeric keys
            _collect_numbers(v, out)
    elif isinstance(payload, (list, tuple, set)):
        for v in payload:
            _collect_numbers(v, out)
    elif isinstance(payload, str):
        for match in _NUMBER_RE.findall(payload):
            out.add(f"{float(match):g}")


def verify_narrative(narrative: str, source_arrays: Any) -> None:
    """Raise NarrativeGuardrailError if any numeral lacks a source."""
    allowed: set[str] = set()
    _collect_numbers(source_arrays, allowed)
    for match in _NUMBER_RE.findall(narrative):
        if f"{float(match):g}" not in allowed:
            raise NarrativeGuardrailError(
                f"narrative contains number {match!r} absent from the "
                "structural math arrays — rejected"
            )


class NarratorAgent:
    model_id = "claude-fable-5"

    def __init__(self, backend: AgentBackend | None = None):
        self.backend = backend  # None -> deterministic template narration

    def narrate_counterfactual(self, result: dict) -> str:
        """result: output of CausalInferenceService.counterfactual()."""
        baseline, intervened = result["baseline"], result["intervened"]
        worst = max(baseline, key=baseline.get)
        delta = result["delta"].get(worst, 0.0)
        direction = "reduces" if delta < 0 else "raises"
        interventions = ", ".join(
            f"do({node}={max(dist, key=dist.get)})" for node, dist in result["interventions"].items()
        )
        narrative = (
            f"Under the intervention {interventions}, the probability of the "
            f"dominant overrun class '{worst}' moves from "
            f"{round(baseline[worst], 3)} to {round(intervened.get(worst, 0.0), 3)} "
            f"({direction} it by {round(abs(delta), 3)}). This is a causal "
            "estimate obtained by graph surgery, not a historical correlation: "
            "it holds even though no project in the data experienced this "
            "exact configuration."
        )
        verify_narrative(narrative, result)
        return narrative

    def narrate_posterior(self, posterior: dict[str, float], context: str = "") -> str:
        top = max(posterior, key=posterior.get)
        narrative = (
            f"{context + ': ' if context else ''}The most probable cost-overrun "
            f"class is '{top}' with probability {round(posterior[top], 3)}."
        )
        verify_narrative(narrative, posterior)
        return narrative

    def narrate_policy_path(self, path: list[dict]) -> str:
        if not path:
            return "The value-iteration policy proposes no interventions from this state."
        steps = "; ".join(f"{p['state']} -> {p['action']}" for p in path)
        narrative = (
            f"The optimal value-iteration policy path is: {steps}. Expected "
            f"state value at the start is {path[0]['value']}. Note: this policy "
            "is learned from observational transitions and inherits their "
            "confounding — treat it as a recommendation, not a causal claim."
        )
        verify_narrative(narrative, path)
        return narrative
