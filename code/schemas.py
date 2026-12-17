"""Pydantic and dataclass schemas for the campaign planning agent and output contract."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("boolean is not allowed for numeric field")
    return value


def _require_finite(value: Optional[float]) -> Optional[float]:
    if value is not None and not math.isfinite(value):
        raise ValueError("numeric value must be finite")
    return value


# ---------------------------------------------------------------------------
# Source dataset records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RequestRecord:
    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: Optional[date]
    budget_usd: Decimal
    objective: str
    success_event: str
    outcome_value_usd: Optional[Decimal]
    incentive_cost_usd: Decimal
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: Decimal


@dataclass(frozen=True)
class CaseScope:
    scope_id: str
    case_id: Optional[str]
    country: str
    region: Optional[str]
    audience: str
    platform: str
    channel: str
    device: Optional[str]
    os: Optional[str]
    language: Optional[str]
    age_band: Optional[str]
    eligible: Optional[int]
    max_spend_usd: Optional[Decimal]


@dataclass(frozen=True)
class AdRecord:
    ad_id: str
    campaign_id: str
    ad_copy: str
    cta: str
    media_path: str
    ad_source: Literal["campaign", "peer"]
    brand: str


@dataclass(frozen=True)
class DeliveryRecord:
    delivery_id: str
    scope_id: str
    delivery_date: date
    impressions: int
    clicks: int
    interactions: Optional[int]
    video_starts: Optional[int]
    spend_usd: Decimal
    ad_id: str


@dataclass(frozen=True)
class OutcomeReport:
    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: Optional[int]
    reported_on: date
    settles_on: Optional[date]
    measurement_definition: Optional[str]


@dataclass(frozen=True)
class SecondaryReport:
    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int]
    denominator: Optional[int]
    window_days: int
    reported_on: date
    settles_on: Optional[date]


@dataclass(frozen=True)
class AdLimitRule:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Optional[Decimal]
    remaining_capacity: Optional[int]
    effective_on: date
    reported_on: date
    reason: str

    @property
    def is_indivisible(self) -> bool:
        low = self.reason.lower()
        return "indivisible" in low or "no partial" in low


@dataclass(frozen=True)
class ABTestArmRow:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: date


@dataclass(frozen=True)
class VideoSegmentMetric:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: Optional[int]
    reported_on: date


# ---------------------------------------------------------------------------
# Output CSV JSON contract (dataset/output_json.md)
# ---------------------------------------------------------------------------


class ScopeRef(BaseModel):
    model_config = ConfigDict(extra="allow")
    scope_id: str


class AllocationItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float

    @field_validator("allocation_usd", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        return _reject_bool(v)

    @field_validator("allocation_usd")
    @classmethod
    def _validate_finite(cls, v: float) -> float:
        _require_finite(v)
        return v


class PrimaryMetricOut(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    value: Optional[float]
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]

    @field_validator("value", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        return _reject_bool(v)

    @field_validator("value")
    @classmethod
    def _validate_finite(cls, v: Optional[float]) -> Optional[float]:
        return _require_finite(v)


class SecondaryMetricOut(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    value: Optional[float]
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: Optional[bool]
    numerator: Optional[int] = None
    denominator: Optional[int] = None

    @field_validator("value", "limit", "numerator", "denominator", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        return _reject_bool(v)

    @field_validator("value", "limit")
    @classmethod
    def _validate_finite(cls, v: Optional[float]) -> Optional[float]:
        return _require_finite(v)


class DecisionMetricItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: Optional[float] = None
    qualifying_outcomes: Optional[int] = None
    primary: PrimaryMetricOut
    secondary: SecondaryMetricOut

    @field_validator("spend_usd", "qualifying_outcomes", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        return _reject_bool(v)

    @field_validator("spend_usd")
    @classmethod
    def _validate_finite(cls, v: Optional[float]) -> Optional[float]:
        return _require_finite(v)


class CreativeRecommendationItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str] = Field(min_length=2)
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None

    @field_validator("estimated_cost_usd", "available_for_test_usd", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        return _reject_bool(v)

    @field_validator("estimated_cost_usd", "available_for_test_usd")
    @classmethod
    def _validate_finite(cls, v: Optional[float]) -> Optional[float]:
        return _require_finite(v)


class EvidenceRefItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    source_id: str
    detail: str


class AgentPlanOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allocations_json: list[AllocationItem]
    unallocated_budget_usd: float = Field(ge=0)
    decision_metrics_json: list[DecisionMetricItem]
    creative_recommendations_json: list[CreativeRecommendationItem]
    comparisons_json: list[ComparisonItem]
    evidence_refs_json: list[EvidenceRefItem]
    rationale: str = Field(min_length=1)

    @field_validator("unallocated_budget_usd", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        return _reject_bool(v)

    @field_validator("unallocated_budget_usd")
    @classmethod
    def _validate_unallocated(cls, v: float) -> float:
        _require_finite(v)
        if v < 0:
            raise ValueError("unallocated_budget_usd must be >= 0")
        return v
