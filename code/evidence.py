"""Cutoff-aware evidence retrieval and exact Decimal metric calculation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from typing import Any, Optional

from loaders import DatasetStore
from schemas import (
    ABTestArmRow,
    AdLimitRule,
    CaseScope,
    DeliveryRecord,
    OutcomeReport,
    RequestRecord,
    SecondaryReport,
    VideoSegmentMetric,
)


def _round2(val: Decimal) -> float:
    return float(val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def format_ms_range(start_ms: int, end_ms: int) -> str:
    def _fmt(ms: int) -> str:
        total_sec = round(ms / 100.0) / 10.0
        mins = int(total_sec // 60)
        rem = round(total_sec - mins * 60, 1)
        if abs(rem - round(rem)) < 1e-6:
            return f"{mins:02d}:{int(round(rem)):02d}"
        return f"{mins:02d}:{rem:04.1f}"

    return f"{_fmt(start_ms)}-{_fmt(end_ms)}"


_BUDGET_PREFIX_RE = re.compile(
    r"(?:\b(?:budget|cap|caps|limit|limits|last|remaining|spend|spending|block|more|reserve|reservation|cost|fee|price)\b\s*(?:(?:is|of|at|to|for|up\s+to|=|:)\s*)*)$",
    re.IGNORECASE,
)
_BUDGET_SUFFIX_RE = re.compile(
    r"^\s*(?:usd\s+)?\b(?:budget|cap|caps|limit|limits|reservation|reservations|block|blocks|spend|spending|ceiling|booking|bookings|max|maximum)\b",
    re.IGNORECASE,
)
_DOLLAR_AMOUNT_RE = re.compile(
    r"(-\s*\$|\$\s*-|\$)([0-9][0-9,]*(?:\.[0-9]+)?)"
)
_ANY_AD_RE = re.compile(r"\bad_\d+\b", re.IGNORECASE)


def _is_budget_amount(text: str, dollar_pos: int, number_end: int) -> bool:
    prefix = text[max(0, dollar_pos - 28) : dollar_pos]
    if _BUDGET_PREFIX_RE.search(prefix):
        return True
    suffix = text[number_end : number_end + 28]
    return bool(_BUDGET_SUFFIX_RE.match(suffix))


def _parse_signed_contribution_usd(
    req: RequestRecord, limit_rule: Optional[AdLimitRule], ad_id: str
) -> Optional[Decimal]:
    """Extract signed per-outcome contribution when outcome_value_usd is omitted in CSV."""
    if req.outcome_value_usd is not None:
        return req.outcome_value_usd
    if limit_rule and limit_rule.reason:
        m = re.search(
            r"contribution\s+is\s+(-\s*\$|\$\s*-|\$)([0-9][0-9,]*(?:\.[0-9]+)?)",
            limit_rule.reason,
            re.IGNORECASE,
        )
        if m:
            try:
                val = Decimal(m.group(2).replace(",", ""))
                return -val if "-" in m.group(1) else val
            except InvalidOperation:
                pass
    q = req.question or ""
    ad_re = re.compile(rf"\b{re.escape(ad_id)}\b", re.IGNORECASE)
    for clause in re.split(r"(?:(?<!\d)\.(?!\d)|[;\n])+", q):
        occ = ad_re.search(clause)
        if not occ:
            continue
        # 1. Prefer amounts AFTER ad_id within the same clause (up to the next distinct ad_id)
        after_start = occ.end()
        next_other = None
        for other in _ANY_AD_RE.finditer(clause, after_start):
            if other.group(0).lower() != ad_id.lower():
                next_other = other
                break
        after_end = next_other.start() if next_other else len(clause)
        for m in _DOLLAR_AMOUNT_RE.finditer(clause, after_start, after_end):
            if _is_budget_amount(clause, m.start(1), m.end(2)):
                continue
            if next_other is not None:
                tail_to_other = clause[m.end(2) : next_other.start()]
                if re.search(r"\bfor\s*$", tail_to_other, re.IGNORECASE):
                    continue
            try:
                val = Decimal(m.group(2).replace(",", ""))
                return -val if "-" in m.group(1) else val
            except InvalidOperation:
                pass

        # 2. Fallback to amounts BEFORE ad_id within the same clause (after any prior distinct ad_id)
        before_start = 0
        for other in _ANY_AD_RE.finditer(clause, 0, occ.start()):
            if other.group(0).lower() != ad_id.lower():
                before_start = other.end()
        before_matches = list(_DOLLAR_AMOUNT_RE.finditer(clause, before_start, occ.start()))
        for m in reversed(before_matches):
            if _is_budget_amount(clause, m.start(1), m.end(2)):
                continue
            try:
                val = Decimal(m.group(2).replace(",", ""))
                return -val if "-" in m.group(1) else val
            except InvalidOperation:
                pass
    return None
def get_effective_ad_limit(
    store: DatasetStore, scope_id: str, ad_id: str, as_of: date
) -> Optional[AdLimitRule]:
    rules = store.ad_limits_by_pair.get((scope_id, ad_id), [])
    applicable = [
        r for r in rules if r.reported_on <= as_of and r.effective_on <= as_of
    ]
    if not applicable:
        return None
    applicable.sort(key=lambda r: (r.effective_on, r.reported_on, r.limit_id))
    return applicable[-1]


def get_latest_outcome_state(
    store: DatasetStore, delivery_id: str, event: str, as_of: date
) -> tuple[Optional[OutcomeReport], Optional[OutcomeReport]]:
    """Return (latest_settled, latest_pending) for (delivery_id, event) on or before as_of."""
    settled: Optional[OutcomeReport] = None
    pending: Optional[OutcomeReport] = None
    for r in store.outcomes_by_delivery.get(delivery_id, []):
        if r.event != event or r.reported_on > as_of:
            continue
        if r.count is not None:
            if settled is None or (r.reported_on, r.report_id) >= (
                settled.reported_on,
                settled.report_id,
            ):
                settled = r
        elif r.settles_on is not None and r.settles_on > as_of:
            if pending is None or (r.reported_on, r.report_id) >= (
                pending.reported_on,
                pending.report_id,
            ):
                pending = r
    if settled is not None and pending is not None:
        if (settled.reported_on, settled.report_id) >= (
            pending.reported_on,
            pending.report_id,
        ):
            pending = None
    return settled, pending


def get_latest_outcome(
    store: DatasetStore, delivery_id: str, event: str, as_of: date
) -> Optional[OutcomeReport]:
    settled, pending = get_latest_outcome_state(store, delivery_id, event, as_of)
    return settled or pending


def get_all_latest_outcomes(
    store: DatasetStore, delivery_id: str, as_of: date
) -> list[OutcomeReport]:
    by_event: dict[str, OutcomeReport] = {}
    for r in store.outcomes_by_delivery.get(delivery_id, []):
        if r.reported_on <= as_of:
            prev = by_event.get(r.event)
            if prev is None:
                by_event[r.event] = r
            elif prev.count is not None and r.count is None:
                continue
            elif prev.count is None and r.count is not None:
                by_event[r.event] = r
            elif (r.reported_on, r.report_id) > (
                prev.reported_on,
                prev.report_id,
            ):
                by_event[r.event] = r
    return list(by_event.values())


def get_latest_secondary_state(
    store: DatasetStore, delivery_id: str, metric: str, as_of: date
) -> tuple[Optional[SecondaryReport], Optional[SecondaryReport]]:
    """Return (latest_settled, latest_pending) for (delivery_id, metric) on or before as_of."""
    settled: Optional[SecondaryReport] = None
    pending: Optional[SecondaryReport] = None
    for r in store.secondary_by_delivery.get(delivery_id, []):
        if r.metric != metric or r.reported_on > as_of:
            continue
        if r.numerator is not None and r.denominator is not None:
            if settled is None or (r.reported_on, r.report_id) >= (
                settled.reported_on,
                settled.report_id,
            ):
                settled = r
        elif r.settles_on is not None and r.settles_on > as_of:
            if pending is None or (r.reported_on, r.report_id) >= (
                pending.reported_on,
                pending.report_id,
            ):
                pending = r
    if settled is not None and pending is not None:
        if (settled.reported_on, settled.report_id) >= (
            pending.reported_on,
            pending.report_id,
        ):
            pending = None
    return settled, pending


def get_latest_secondary(
    store: DatasetStore, delivery_id: str, metric: str, as_of: date
) -> Optional[SecondaryReport]:
    settled, pending = get_latest_secondary_state(store, delivery_id, metric, as_of)
    return settled or pending


def compute_pair_metrics(
    store: DatasetStore,
    req: RequestRecord,
    scope: CaseScope,
    ad_id: str,
    deliveries: list[DeliveryRecord],
) -> dict[str, Any]:
    """Compute exact primary & secondary metrics for an (ad_id, scope_id) pair at as_of."""
    total_spend = sum((d.spend_usd for d in deliveries), Decimal(0))
    total_impressions = sum(d.impressions for d in deliveries)
    total_clicks = sum(d.clicks for d in deliveries)

    outcomes_sum = 0
    outcomes_settled_count = 0
    outcomes_pending_dates: list[str] = []
    outcome_report_ids: list[str] = []
    funnel_events: dict[str, int] = {}

    sec_num = 0
    sec_den = 0
    sec_settled_count = 0
    sec_pending_dates: list[str] = []
    sec_report_ids: list[str] = []
    sec_window_days: Optional[int] = None

    delivery_details: list[dict[str, Any]] = []
    for d in sorted(deliveries, key=lambda x: (x.delivery_date, x.delivery_id)):
        all_out = get_all_latest_outcomes(store, d.delivery_id, req.as_of)
        d_funnel: dict[str, Any] = {}
        d_outcome_obj: Optional[dict[str, Any]] = None

        settled_out, pending_out = get_latest_outcome_state(
            store, d.delivery_id, req.success_event, req.as_of
        )
        if settled_out is not None:
            outcome_report_ids.append(settled_out.report_id)
            outcomes_sum += settled_out.count  # type: ignore[operator]
            outcomes_settled_count += 1
            d_outcome_obj = {
                "report_id": settled_out.report_id,
                "count": settled_out.count,
                "reported_on": settled_out.reported_on.isoformat(),
                "settles_on": settled_out.settles_on.isoformat() if settled_out.settles_on else None,
                "measurement_definition": settled_out.measurement_definition,
            }
        if pending_out is not None:
            if pending_out.report_id not in outcome_report_ids:
                outcome_report_ids.append(pending_out.report_id)
            if pending_out.settles_on is not None:
                outcomes_pending_dates.append(pending_out.settles_on.isoformat())
            if d_outcome_obj is None:
                d_outcome_obj = {
                    "report_id": pending_out.report_id,
                    "count": None,
                    "reported_on": pending_out.reported_on.isoformat(),
                    "settles_on": pending_out.settles_on.isoformat() if pending_out.settles_on else None,
                    "measurement_definition": pending_out.measurement_definition,
                }
            else:
                d_outcome_obj["pending_report_id"] = pending_out.report_id
                d_outcome_obj["pending_settles_on"] = (
                    pending_out.settles_on.isoformat() if pending_out.settles_on else None
                )

        for o in all_out:
            if o.event == req.success_event:
                continue
            if o.count is not None:
                funnel_events[o.event] = funnel_events.get(o.event, 0) + o.count
            d_funnel[o.event] = {
                "report_id": o.report_id,
                "stage": o.stage,
                "count": o.count,
                "reported_on": o.reported_on.isoformat(),
                "settles_on": o.settles_on.isoformat() if o.settles_on else None,
                "measurement_definition": o.measurement_definition,
            }

        settled_sec, pending_sec = get_latest_secondary_state(
            store, d.delivery_id, req.secondary_metric, req.as_of
        )
        d_sec_obj: Optional[dict[str, Any]] = None
        if settled_sec is not None:
            sec_report_ids.append(settled_sec.report_id)
            sec_window_days = settled_sec.window_days
            sec_num += settled_sec.numerator  # type: ignore[operator]
            sec_den += settled_sec.denominator  # type: ignore[operator]
            sec_settled_count += 1
            d_sec_obj = {
                "report_id": settled_sec.report_id,
                "numerator": settled_sec.numerator,
                "denominator": settled_sec.denominator,
                "window_days": settled_sec.window_days,
                "reported_on": settled_sec.reported_on.isoformat(),
                "settles_on": settled_sec.settles_on.isoformat() if settled_sec.settles_on else None,
            }
        if pending_sec is not None:
            if pending_sec.report_id not in sec_report_ids:
                sec_report_ids.append(pending_sec.report_id)
            if sec_window_days is None:
                sec_window_days = pending_sec.window_days
            if pending_sec.settles_on is not None:
                sec_pending_dates.append(pending_sec.settles_on.isoformat())
            if d_sec_obj is None:
                d_sec_obj = {
                    "report_id": pending_sec.report_id,
                    "numerator": None,
                    "denominator": None,
                    "window_days": pending_sec.window_days,
                    "reported_on": pending_sec.reported_on.isoformat(),
                    "settles_on": pending_sec.settles_on.isoformat() if pending_sec.settles_on else None,
                }
            else:
                d_sec_obj["pending_report_id"] = pending_sec.report_id
                d_sec_obj["pending_settles_on"] = (
                    pending_sec.settles_on.isoformat() if pending_sec.settles_on else None
                )

        delivery_details.append(
            {
                "delivery_id": d.delivery_id,
                "delivery_date": d.delivery_date.isoformat(),
                "impressions": d.impressions,
                "clicks": d.clicks,
                "interactions": d.interactions,
                "video_starts": d.video_starts,
                "spend_usd": float(d.spend_usd),
                "outcome_report": d_outcome_obj,
                "secondary_report": d_sec_obj,
                "other_events": d_funnel,
            }
        )

    limit_rule = get_effective_ad_limit(store, scope.scope_id, ad_id, req.as_of)

    # Primary metric
    primary_value: Optional[float] = None
    primary_unit = "USD" if req.objective in ("cost_per_outcome", "net_value") else "count"
    effective_outcome_value = _parse_signed_contribution_usd(req, limit_rule, ad_id)
    if not deliveries:
        primary_status = "unavailable"
    elif outcomes_settled_count > 0:
        primary_status = "partial_window" if outcomes_pending_dates else "confirmed"
        if req.objective == "cost_per_outcome":
            if outcomes_sum > 0:
                primary_value = _round2(total_spend / Decimal(outcomes_sum))
            else:
                primary_status = "pending" if outcomes_pending_dates else "unavailable"
        elif req.objective == "max_confirmed_outcomes":
            primary_value = int(outcomes_sum)
        elif req.objective == "net_value":
            if effective_outcome_value is not None:
                net_val = (
                    Decimal(outcomes_sum)
                    * (effective_outcome_value - req.incentive_cost_usd)
                    - total_spend
                )
                primary_value = _round2(net_val)
            else:
                primary_status = "unavailable"
    elif outcomes_pending_dates:
        primary_status = "pending"
    else:
        primary_status = "unavailable"

    # Secondary metric
    sec_value: Optional[float] = None
    sec_meets_limit: Optional[bool] = None
    if not deliveries:
        sec_status = "unavailable"
    elif sec_settled_count > 0 and sec_den > 0:
        exact_pct = Decimal(sec_num) / Decimal(sec_den) * Decimal(100)
        sec_value = _round2(exact_pct)
        sec_status = "partial_window" if sec_pending_dates else "confirmed"
        if req.secondary_operator == "<=":
            sec_meets_limit = exact_pct <= req.secondary_limit_pct
        elif req.secondary_operator == ">=":
            sec_meets_limit = exact_pct >= req.secondary_limit_pct
    elif sec_pending_dates:
        sec_status = "pending"
    else:
        sec_status = "unavailable"

    return {
        "ad_variant_id": ad_id,
        "scope_id": scope.scope_id,
        "scope_eligible": scope.eligible == 1,
        "scope_region": scope.region,
        "scope_country": scope.country,
        "scope_audience": scope.audience,
        "scope_platform": scope.platform,
        "scope_channel": scope.channel,
        "scope_language": scope.language,
        "scope_max_spend_usd": float(scope.max_spend_usd) if scope.max_spend_usd is not None else None,
        "ad_limit": (
            {
                "limit_id": limit_rule.limit_id,
                "max_spend_usd": float(limit_rule.max_spend_usd)
                if limit_rule.max_spend_usd is not None
                else None,
                "remaining_capacity": limit_rule.remaining_capacity,
                "is_indivisible": limit_rule.is_indivisible,
                "effective_on": limit_rule.effective_on.isoformat(),
                "reported_on": limit_rule.reported_on.isoformat(),
                "reason": limit_rule.reason,
            }
            if limit_rule
            else None
        ),
        "spend_usd": float(total_spend),
        "impressions": total_impressions,
        "clicks": total_clicks,
        "qualifying_outcomes": outcomes_sum if outcomes_settled_count > 0 else None,
        "outcomes_pending_settles_on": sorted(set(outcomes_pending_dates)),
        "funnel_events": funnel_events,
        "primary": {
            "name": req.objective,
            "value": primary_value,
            "unit": primary_unit,
            "status": primary_status,
        },
        "secondary": {
            "name": req.secondary_metric,
            "value": sec_value,
            "unit": "percent",
            "status": sec_status,
            "operator": req.secondary_operator,
            "limit": float(req.secondary_limit_pct),
            "meets_limit": sec_meets_limit,
            "numerator": sec_num if sec_settled_count > 0 else None,
            "denominator": sec_den if sec_settled_count > 0 else None,
            "window_days": sec_window_days,
            "pending_settles_on": sorted(set(sec_pending_dates)),
        },
        "source_ids": {
            "delivery_ids": [d["delivery_id"] for d in delivery_details],
            "outcome_report_ids": outcome_report_ids,
            "secondary_report_ids": sec_report_ids,
            "ad_limit_id": limit_rule.limit_id if limit_rule else None,
        },
        "deliveries": delivery_details,
    }


def build_case_scopes_and_limits(store: DatasetStore, req: RequestRecord) -> dict[str, Any]:
    scopes = store.scopes_by_case.get(req.case_id, [])
    scope_list = []
    for s in sorted(scopes, key=lambda x: x.scope_id):
        # Find any ad limits on this scope effective by as_of
        scope_ad_limits = []
        for (sid, aid), rules in store.ad_limits_by_pair.items():
            if sid == s.scope_id:
                eff = get_effective_ad_limit(store, sid, aid, req.as_of)
                if eff is not None:
                    scope_ad_limits.append(
                        {
                            "limit_id": eff.limit_id,
                            "ad_id": aid,
                            "max_spend_usd": float(eff.max_spend_usd)
                            if eff.max_spend_usd is not None
                            else None,
                            "remaining_capacity": eff.remaining_capacity,
                            "is_indivisible": eff.is_indivisible,
                            "effective_on": eff.effective_on.isoformat(),
                            "reported_on": eff.reported_on.isoformat(),
                            "reason": eff.reason,
                        }
                    )
        scope_list.append(
            {
                "scope_id": s.scope_id,
                "country": s.country,
                "region": s.region,
                "audience": s.audience,
                "platform": s.platform,
                "channel": s.channel,
                "device": s.device,
                "os": s.os,
                "language": s.language,
                "age_band": s.age_band,
                "eligible": s.eligible == 1,
                "max_spend_usd": float(s.max_spend_usd) if s.max_spend_usd is not None else None,
                "ad_limits": sorted(scope_ad_limits, key=lambda x: x["ad_id"]),
            }
        )
    return {
        "case_id": req.case_id,
        "campaign_id": req.campaign_id,
        "as_of": req.as_of.isoformat(),
        "decision_deadline": req.decision_deadline.isoformat() if req.decision_deadline else None,
        "budget_usd": float(req.budget_usd),
        "objective": req.objective,
        "success_event": req.success_event,
        "outcome_value_usd": float(req.outcome_value_usd) if req.outcome_value_usd is not None else None,
        "incentive_cost_usd": float(req.incentive_cost_usd),
        "secondary_metric": req.secondary_metric,
        "secondary_operator": req.secondary_operator,
        "secondary_limit_pct": float(req.secondary_limit_pct),
        "scopes": scope_list,
    }


def build_case_performance(
    store: DatasetStore, req: RequestRecord, include_peer: bool = True
) -> dict[str, Any]:
    scopes = store.scopes_by_case.get(req.case_id, [])
    pair_metrics: list[dict[str, Any]] = []
    for scope in sorted(scopes, key=lambda x: x.scope_id):
        scope_deliveries = [
            d
            for d in store.deliveries_by_scope.get(scope.scope_id, [])
            if d.delivery_date <= req.as_of
        ]
        by_ad: dict[str, list[DeliveryRecord]] = {}
        for d in scope_deliveries:
            by_ad.setdefault(d.ad_id, []).append(d)
        for ad_id in sorted(by_ad):
            pm = compute_pair_metrics(store, req, scope, ad_id, by_ad[ad_id])
            ad_rec = store.ads_by_id.get(ad_id)
            pm["ad_source"] = ad_rec.ad_source if ad_rec else "unknown"
            pm["brand"] = ad_rec.brand if ad_rec else ""
            pair_metrics.append(pm)

    peer_benchmarks: list[dict[str, Any]] = []
    if include_peer:
        for ad in sorted(store.ads_by_campaign.get(req.campaign_id, []), key=lambda a: a.ad_id):
            if ad.ad_source != "peer":
                continue
            p_deliveries = [
                d
                for d in store.deliveries_by_ad.get(ad.ad_id, [])
                if d.delivery_date <= req.as_of
            ]
            by_scope: dict[str, list[DeliveryRecord]] = {}
            for d in p_deliveries:
                by_scope.setdefault(d.scope_id, []).append(d)
            for sid in sorted(by_scope):
                sc = store.scopes_by_id.get(sid)
                if sc is None:
                    continue
                pm = compute_pair_metrics(store, req, sc, ad.ad_id, by_scope[sid])
                pm["ad_source"] = "peer"
                pm["brand"] = ad.brand
                peer_benchmarks.append(pm)

    referenced_deliveries: list[dict[str, Any]] = []
    seen_ref_dids: set[str] = set()
    for did in re.findall(r"\bdelivery_\d+\b", req.question or ""):
        if did in seen_ref_dids:
            continue
        seen_ref_dids.add(did)
        d = store.deliveries_by_id.get(did)
        if not d or d.delivery_date > req.as_of:
            continue
        sc = store.scopes_by_id.get(d.scope_id)
        if sc is None:
            continue
        pm = compute_pair_metrics(store, req, sc, d.ad_id, [d])
        ad_rec = store.ads_by_id.get(d.ad_id)
        pm["delivery_id"] = did
        pm["belongs_to_case"] = sc.case_id == req.case_id
        pm["ad_source"] = ad_rec.ad_source if ad_rec else "unknown"
        pm["brand"] = ad_rec.brand if ad_rec else ""
        # Also include ALL cutoff outcome/secondary reports for this delivery (even if event/metric differs!)
        all_outcomes = [
            {
                "report_id": o.report_id,
                "event": o.event,
                "stage": o.stage,
                "count": o.count,
                "reported_on": o.reported_on.isoformat(),
                "settles_on": o.settles_on.isoformat() if o.settles_on else None,
                "measurement_definition": o.measurement_definition,
            }
            for o in store.outcomes_by_delivery.get(did, [])
            if o.reported_on <= req.as_of
        ]
        all_secondary = [
            {
                "report_id": s.report_id,
                "metric": s.metric,
                "numerator": s.numerator,
                "denominator": s.denominator,
                "window_days": s.window_days,
                "reported_on": s.reported_on.isoformat(),
                "settles_on": s.settles_on.isoformat() if s.settles_on else None,
            }
            for s in store.secondary_by_delivery.get(did, [])
            if s.reported_on <= req.as_of
        ]
        pm["all_cutoff_outcomes"] = all_outcomes
        pm["all_cutoff_secondary"] = all_secondary
        pm["source_ids"]["all_outcome_report_ids"] = [o["report_id"] for o in all_outcomes]
        pm["source_ids"]["all_secondary_report_ids"] = [s["report_id"] for s in all_secondary]
        referenced_deliveries.append(pm)

    return {
        "case_id": req.case_id,
        "as_of": req.as_of.isoformat(),
        "pairs": pair_metrics,
        "peer_benchmarks": peer_benchmarks,
        "referenced_deliveries": referenced_deliveries,
    }


def build_case_ab_tests(store: DatasetStore, req: RequestRecord) -> dict[str, Any]:
    scopes = store.scopes_by_case.get(req.case_id, [])
    case_scope_ids = {s.scope_id for s in scopes}
    case_delivery_ids = {
        d.delivery_id
        for sid in case_scope_ids
        for d in store.deliveries_by_scope.get(sid, [])
        if d.delivery_date <= req.as_of
    }
    matching_cids: set[str] = set()
    for did in case_delivery_ids:
        for row in store.ab_tests_by_delivery.get(did, []):
            matching_cids.add(row.comparison_id)

    # Do NOT pull unrelated AB tests from other cases just because they share a campaign_id.
    # Only include AB tests whose deliveries belong to this case's scopes.

    comparisons: list[dict[str, Any]] = []
    for cid in sorted(matching_cids):
        all_cid_rows = store.ab_tests_by_id[cid]
        if any(r.reported_on > req.as_of for r in all_cid_rows):
            continue
        rows = list(all_cid_rows)
        if not rows:
            continue
        arms_map: dict[str, list[ABTestArmRow]] = {}
        for r in rows:
            arms_map.setdefault(r.arm_id, []).append(r)

        arm_summaries = []
        for arm_id in sorted(arms_map):
            arm_rows = arms_map[arm_id]
            cutoff_arm_rows = []
            for row in arm_rows:
                delivery = store.deliveries_by_id.get(row.delivery_id)
                if (
                    row.reported_on <= req.as_of
                    and delivery is not None
                    and delivery.delivery_date <= req.as_of
                ):
                    cutoff_arm_rows.append(row)
            dids = list(dict.fromkeys(r.delivery_id for r in cutoff_arm_rows))
            deliveries = [
                store.deliveries_by_id[did]
                for did in dids
                if did in store.deliveries_by_id
            ]
            if not deliveries:
                continue
            # Use the first delivery's scope (or summarize across deliveries)
            ad_ids = sorted({d.ad_id for d in deliveries})
            scope_ids = sorted({d.scope_id for d in deliveries})
            first_scope = store.scopes_by_id.get(deliveries[0].scope_id)
            if first_scope is None:
                continue
            pooled = compute_pair_metrics(store, req, first_scope, ad_ids[0], deliveries)
            assignment_methods = list(
                dict.fromkeys(r.assignment_method for r in cutoff_arm_rows if r.assignment_method)
            )
            changed_elements = list(
                dict.fromkeys(r.changed_element for r in cutoff_arm_rows if r.changed_element)
            )
            held_fixed_vals = list(
                dict.fromkeys(r.held_fixed for r in cutoff_arm_rows if r.held_fixed)
            )
            arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "ad_ids": ad_ids,
                    "scope_ids": scope_ids,
                    "delivery_ids": dids,
                    "assignment_method": "; ".join(assignment_methods),
                    "changed_element": "; ".join(changed_elements),
                    "held_fixed": "; ".join(held_fixed_vals),
                    "reported_on": max(r.reported_on for r in cutoff_arm_rows).isoformat(),
                    "pooled_metrics": {
                        "spend_usd": pooled["spend_usd"],
                        "impressions": pooled["impressions"],
                        "clicks": pooled["clicks"],
                        "qualifying_outcomes": pooled["qualifying_outcomes"],
                        "primary": pooled["primary"],
                        "secondary": pooled["secondary"],
                        "source_ids": pooled["source_ids"],
                    },
                }
            )
        if arm_summaries:
            comparisons.append(
                {
                    "comparison_id": cid,
                    "reported_on": max(r.reported_on for r in rows).isoformat(),
                    "in_case_scopes": any(
                        did in case_delivery_ids
                        for r in rows
                        for did in [r.delivery_id]
                    ),
                    "arms": arm_summaries,
                }
            )

    return {"case_id": req.case_id, "as_of": req.as_of.isoformat(), "comparisons": comparisons}


def build_case_video_segments(store: DatasetStore, req: RequestRecord) -> dict[str, Any]:
    scopes = store.scopes_by_case.get(req.case_id, [])
    case_scope_ids = {s.scope_id for s in scopes}
    campaign_ad_ids = {a.ad_id for a in store.ads_by_campaign.get(req.campaign_id, [])}

    segments_out: list[dict[str, Any]] = []
    for did, segs in sorted(store.video_segments_by_delivery.items()):
        d = store.deliveries_by_id.get(did)
        if not d or d.delivery_date > req.as_of:
            continue
        if d.scope_id not in case_scope_ids and d.ad_id not in campaign_ad_ids:
            continue
        ad_rec = store.ads_by_id.get(d.ad_id)
        sc = store.scopes_by_id.get(d.scope_id)
        for seg in sorted(segs, key=lambda x: (x.segment_start_ms, x.segment_end_ms)):
            if seg.reported_on > req.as_of:
                continue
            ctr_per_100 = (
                round(seg.cta_clicks / seg.playbacks_at_start * 100.0, 2)
                if (seg.cta_clicks is not None and seg.playbacks_at_start > 0)
                else None
            )
            retention_pct = (
                round(seg.playbacks_at_end / seg.playbacks_at_start * 100.0, 2)
                if seg.playbacks_at_start > 0
                else None
            )
            segments_out.append(
                {
                    "segment_report_id": seg.segment_report_id,
                    "delivery_id": did,
                    "in_case_scope": d.scope_id in case_scope_ids,
                    "scope_id": d.scope_id,
                    "region": sc.region if sc else None,
                    "ad_id": d.ad_id,
                    "ad_source": ad_rec.ad_source if ad_rec else None,
                    "media_path": ad_rec.media_path if ad_rec else "",
                    "segment_start_ms": seg.segment_start_ms,
                    "segment_end_ms": seg.segment_end_ms,
                    "timestamp_range": format_ms_range(seg.segment_start_ms, seg.segment_end_ms),
                    "playbacks_at_start": seg.playbacks_at_start,
                    "playbacks_at_end": seg.playbacks_at_end,
                    "retention_pct": retention_pct,
                    "cta_clicks": seg.cta_clicks,
                    "cta_clicks_per_100_playbacks": ctr_per_100,
                    "reported_on": seg.reported_on.isoformat(),
                }
            )
    return {"case_id": req.case_id, "as_of": req.as_of.isoformat(), "segments": segments_out}
