"""MODULE 1 — Unified data ingestion contract (Pydantic v2, strict).

Every artifact entering the engine — qualitative maturity matrices,
quantitative KPI vectors, unstructured text traces, and organizational
transformation invariants — is validated through these models before it
can reach any ML paradigm. This is the single source of truth for the
Unified State Layer.

Thesis grounding
----------------
* Maturity grid: IB2M four domains (Social, Contract, Results, Interface)
  scored 1-5 per invariant (Ch. 2, annexes).
* Drift factors D1-D12 (Ch. 5, Table 5.2) as binary synthetic nodes.
* Target node: 4-state cost-overrun classes (Ch. 5, Table 5.9 — AIC/BIC
  optimum): <1%, 1-10%, 10-100%, >=100%.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


# --------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------

class MaturityDomain(str, enum.Enum):
    """The four IB2M invariant domains (thesis Ch. 2)."""

    SOCIAL = "social"          # Integration, HR, Communication
    CONTRACT = "contract"      # Risk & Scope
    RESULTS = "results"        # Cost, Quality, Time
    INTERFACE = "interface"    # Suppliers & External Stakeholders


class TraceSource(str, enum.Enum):
    STATUS_REPORT = "status_report"
    GIT_COMMIT = "git_commit"
    CHAT = "chat"              # Slack / Teams trace logs


class DriftFactor(str, enum.Enum):
    """Drift factors D1-D12 (thesis Ch. 5, Table 5.2)."""

    D1_WRONG_PM = "D1"                 # Not assigning the right Project Manager
    D2_POOR_COMMUNICATION = "D2"       # Team works in silos
    D3_REQUIREMENTS_CONTRACT = "D3"    # Requirements / contractual policy issues
    D4_NO_RISK_ANALYSIS = "D4"         # No front risk analysis & contingency
    D5_VAGUE_SCOPE = "D5"              # Not specific enough with scope
    D6_NO_DEVIATION_METRIC = "D6"      # No metric for detecting deviations
    D7_UNREALISTIC_REPORTS = "D7"      # Reports don't reflect reality
    D8_OPTIMISM_BIAS = "D8"            # Overoptimistic bias (time, cost)
    D9_QUALITY_ISSUES = "D9"           # Quality issues
    D10_NO_CHANGE_TRACKING = "D10"     # No historical change tracking system
    D11_LATE_SUPPLIERS = "D11"         # Late delivery from suppliers
    D12_NO_HORIZONTAL_INTEGRATION = "D12"  # Lack of horizontal integration


class DriftCategory(str, enum.Enum):
    """Intermediate drift aggregates between synthetic nodes and target."""

    ORGANIZATIONAL = "organizational_drift"   # D1, D2, D12
    TECHNICAL = "technical_drift"             # D3, D5, D6, D7, D9
    STRUCTURAL = "structural_drift"           # D4, D8, D10, D11


class CostOverrunClass(str, enum.Enum):
    """4-state target node (thesis Ch. 5 §5.3.6, AIC/BIC optimum)."""

    NEGLIGIBLE = "lt_1pct"        # Overcost < 1%
    MODERATE = "1_to_10pct"       # 1% <= Overcost < 10%
    SEVERE = "10_to_100pct"       # 10% <= Overcost < 100%
    CATASTROPHIC = "gte_100pct"   # Overcost >= 100%

    @classmethod
    def from_ratio(cls, overrun_ratio: float) -> "CostOverrunClass":
        """Discretize a cost-overrun ratio (loss / budget) into the target states."""
        if overrun_ratio < 0.01:
            return cls.NEGLIGIBLE
        if overrun_ratio < 0.10:
            return cls.MODERATE
        if overrun_ratio < 1.00:
            return cls.SEVERE
        return cls.CATASTROPHIC


DRIFT_CATEGORY_MAP: dict[DriftFactor, DriftCategory] = {
    DriftFactor.D1_WRONG_PM: DriftCategory.ORGANIZATIONAL,
    DriftFactor.D2_POOR_COMMUNICATION: DriftCategory.ORGANIZATIONAL,
    DriftFactor.D12_NO_HORIZONTAL_INTEGRATION: DriftCategory.ORGANIZATIONAL,
    DriftFactor.D3_REQUIREMENTS_CONTRACT: DriftCategory.TECHNICAL,
    DriftFactor.D5_VAGUE_SCOPE: DriftCategory.TECHNICAL,
    DriftFactor.D6_NO_DEVIATION_METRIC: DriftCategory.TECHNICAL,
    DriftFactor.D7_UNREALISTIC_REPORTS: DriftCategory.TECHNICAL,
    DriftFactor.D9_QUALITY_ISSUES: DriftCategory.TECHNICAL,
    DriftFactor.D4_NO_RISK_ANALYSIS: DriftCategory.STRUCTURAL,
    DriftFactor.D8_OPTIMISM_BIAS: DriftCategory.STRUCTURAL,
    DriftFactor.D10_NO_CHANGE_TRACKING: DriftCategory.STRUCTURAL,
    DriftFactor.D11_LATE_SUPPLIERS: DriftCategory.STRUCTURAL,
}


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


# --------------------------------------------------------------------------
# Qualitative maturity matrix
# --------------------------------------------------------------------------

class MaturityCriterion(_StrictModel):
    """One invariant of the IB2M grid, scored on the 1-5 maturity scale."""

    domain: MaturityDomain
    invariant: str = Field(min_length=1, description="e.g. 'RACI matrix', 'Communication plan'")
    level: int = Field(ge=1, le=5, description="Maturity level reached (1-5)")


class MaturityAssessment(_StrictModel):
    """A full qualitative maturity evaluation of one project at one date."""

    project_id: str = Field(min_length=1)
    assessed_at: datetime
    criteria: tuple[MaturityCriterion, ...] = Field(min_length=1)

    @property
    def domain_means(self) -> dict[MaturityDomain, float]:
        out: dict[MaturityDomain, list[int]] = {}
        for c in self.criteria:
            out.setdefault(c.domain, []).append(c.level)
        return {d: sum(v) / len(v) for d, v in out.items()}

    @property
    def global_maturity(self) -> float:
        return sum(c.level for c in self.criteria) / len(self.criteria)


# --------------------------------------------------------------------------
# Quantitative KPI vector (Earned Value Management)
# --------------------------------------------------------------------------

class KPIVector(_StrictModel):
    """One EVM snapshot. CPI/SPI are validated against EV/AC/PV when all given."""

    project_id: str = Field(min_length=1)
    period: datetime
    planned_value: float = Field(gt=0, description="PV / BCWS")
    earned_value: float = Field(ge=0, description="EV / BCWP")
    actual_cost: float = Field(gt=0, description="AC / ACWP")
    cpi: Optional[float] = Field(default=None, gt=0, description="Cost Performance Index = EV/AC")
    spi: Optional[float] = Field(default=None, gt=0, description="Schedule Performance Index = EV/PV")

    @model_validator(mode="after")
    def _consistency(self) -> "KPIVector":
        tol = 0.02
        if self.cpi is not None:
            implied = self.earned_value / self.actual_cost
            if abs(self.cpi - implied) > tol * max(implied, 1e-9):
                raise ValueError(
                    f"CPI={self.cpi} inconsistent with EV/AC={implied:.4f} (project {self.project_id})"
                )
        if self.spi is not None:
            implied = self.earned_value / self.planned_value
            if abs(self.spi - implied) > tol * max(implied, 1e-9):
                raise ValueError(
                    f"SPI={self.spi} inconsistent with EV/PV={implied:.4f} (project {self.project_id})"
                )
        return self

    @property
    def effective_cpi(self) -> float:
        return self.cpi if self.cpi is not None else self.earned_value / self.actual_cost

    @property
    def effective_spi(self) -> float:
        return self.spi if self.spi is not None else self.earned_value / self.planned_value


class KPITimeseries(_StrictModel):
    project_id: str = Field(min_length=1)
    points: tuple[KPIVector, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _same_project_sorted(self) -> "KPITimeseries":
        if any(p.project_id != self.project_id for p in self.points):
            raise ValueError("All KPI points must belong to the declared project_id")
        stamps = [p.period for p in self.points]
        if stamps != sorted(stamps):
            raise ValueError("KPI points must be chronologically ordered")
        return self


# --------------------------------------------------------------------------
# Unstructured text traces
# --------------------------------------------------------------------------

class TraceEvent(_StrictModel):
    """A raw unstructured artifact: weekly status, git commit, or chat message."""

    project_id: str = Field(min_length=1)
    source: TraceSource
    timestamp: datetime
    author: Optional[str] = None
    text: str = Field(min_length=1)


# --------------------------------------------------------------------------
# MODULE 1.2 — Organizational Transformation invariants
# --------------------------------------------------------------------------

class TransformationInvariants(_StrictModel):
    """Business/Organizational Transformation risk parameters.

    role_confusion_index (RCI, 0-1):
        RCI = 1 - Jaccard(declared RACI assignments, observed activity
        assignments from traces). 0 = every actor works exactly the role
        the RACI matrix declares; 1 = total mismatch.

    responsibility_drift_delta (unbounded, signed):
        First difference of RCI between two assessment windows:
        delta_t = RCI_t - RCI_{t-1}. Positive = responsibilities are
        drifting away from the declared structure; negative = re-alignment.

    structural_inertia_score (0-1):
        Fraction of structural change requests (reorganizations, role
        redefinitions) still unimplemented after their planned adoption
        window. 1 = the organization absorbs no structural change.
    """

    project_id: str = Field(min_length=1)
    period: datetime
    role_confusion_index: float = Field(ge=0.0, le=1.0)
    responsibility_drift_delta: float
    structural_inertia_score: float = Field(ge=0.0, le=1.0)

    @field_validator("responsibility_drift_delta")
    @classmethod
    def _bounded_delta(cls, v: float) -> float:
        # A first difference of a [0,1] quantity cannot leave [-1, 1].
        if not -1.0 <= v <= 1.0:
            raise ValueError("responsibility_drift_delta must lie in [-1, 1]")
        return v


# --------------------------------------------------------------------------
# Evidence for the causal engine (Observer Agent output)
# --------------------------------------------------------------------------

class EvidenceConfidenceRow(_StrictModel):
    """Soft evidence over one BN node: a distribution across its states."""

    node: str = Field(min_length=1)
    distribution: dict[str, float]

    @field_validator("distribution")
    @classmethod
    def _is_distribution(cls, v: dict[str, float]) -> dict[str, float]:
        if not v:
            raise ValueError("distribution must not be empty")
        if any(p < 0 or p > 1 for p in v.values()):
            raise ValueError("probabilities must lie in [0, 1]")
        total = sum(v.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"distribution must sum to 1 (got {total})")
        return v

    @property
    def is_hard(self) -> bool:
        return any(abs(p - 1.0) < 1e-9 for p in self.distribution.values())


class EvidenceConfidenceMatrix(_StrictModel):
    """Observer Agent output: probabilistic evidence extracted from traces."""

    project_id: str = Field(min_length=1)
    generated_at: datetime
    source_trace_count: int = Field(ge=1)
    rows: tuple[EvidenceConfidenceRow, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_nodes(self) -> "EvidenceConfidenceMatrix":
        nodes = [r.node for r in self.rows]
        if len(nodes) != len(set(nodes)):
            raise ValueError("duplicate node in evidence matrix")
        return self


# --------------------------------------------------------------------------
# Unified project state
# --------------------------------------------------------------------------

class CostOutcome(_StrictModel):
    """Observed target: money lost relative to budget (thesis Table 5.7/5.8)."""

    project_id: str = Field(min_length=1)
    period: datetime
    overrun_ratio: float = Field(ge=0.0, description="money loss / project budget")

    @property
    def overrun_class(self) -> CostOverrunClass:
        return CostOverrunClass.from_ratio(self.overrun_ratio)


class UnifiedProjectState(_StrictModel):
    """One project's complete state snapshot — the row of the unified layer."""

    project_id: str = Field(min_length=1)
    snapshot_at: datetime
    maturity: MaturityAssessment
    kpis: Optional[KPITimeseries] = None
    traces: tuple[TraceEvent, ...] = ()
    transformation: Optional[TransformationInvariants] = None
    drift_observations: dict[DriftFactor, bool] = Field(default_factory=dict)
    outcome: Optional[CostOutcome] = None

    @model_validator(mode="after")
    def _coherent_ids(self) -> "UnifiedProjectState":
        parts: list[str] = [self.maturity.project_id]
        if self.kpis:
            parts.append(self.kpis.project_id)
        if self.transformation:
            parts.append(self.transformation.project_id)
        if self.outcome:
            parts.append(self.outcome.project_id)
        parts.extend(t.project_id for t in self.traces)
        if any(p != self.project_id for p in parts):
            raise ValueError("all components must share the state's project_id")
        return self
