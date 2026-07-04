"""MODULE 1.2 — Organizational Transformation invariant computations.

These three indices quantify the risks of Business/Organizational
Transformation (shifting roles, responsibilities, structures) so they can
enter the unified state layer and, downstream, the causal network's
Organizational/Structural drift nodes.
"""

from __future__ import annotations


def role_confusion_index(
    declared_assignments: dict[str, set[str]],
    observed_assignments: dict[str, set[str]],
) -> float:
    """RCI = 1 - mean Jaccard(declared role activities, observed activities).

    `declared_assignments`: actor -> set of activities per the RACI matrix.
    `observed_assignments`: actor -> set of activities actually performed
    (mined from traces: commits, chat mentions, report authorship).
    Actors present on only one side count as full confusion for that actor.
    """
    actors = set(declared_assignments) | set(observed_assignments)
    if not actors:
        raise ValueError("no actors provided")
    similarities: list[float] = []
    for actor in actors:
        declared = declared_assignments.get(actor, set())
        observed = observed_assignments.get(actor, set())
        union = declared | observed
        similarities.append(len(declared & observed) / len(union) if union else 1.0)
    return 1.0 - sum(similarities) / len(similarities)


def responsibility_drift_delta(rci_previous: float, rci_current: float) -> float:
    """First difference of RCI between two assessment windows (in [-1, 1]).

    Positive: responsibilities drifting away from the declared structure.
    Negative: re-alignment intervention is working.
    """
    for value in (rci_previous, rci_current):
        if not 0.0 <= value <= 1.0:
            raise ValueError("RCI values must lie in [0, 1]")
    return rci_current - rci_previous


def structural_inertia_score(
    change_requests_planned: int,
    change_requests_adopted_on_time: int,
) -> float:
    """Fraction of structural change requests NOT adopted within their window.

    1.0 = the organization absorbs no structural change (maximal inertia).
    """
    if change_requests_planned <= 0:
        raise ValueError("change_requests_planned must be positive")
    if not 0 <= change_requests_adopted_on_time <= change_requests_planned:
        raise ValueError("adopted count must lie in [0, planned]")
    return 1.0 - change_requests_adopted_on_time / change_requests_planned
