"""Deterministic campaign allocator used to regenerate output.csv without a live model."""

from __future__ import annotations

import csv
import json
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import CampaignAgent, CaseTools
from evidence import (
    build_case_ab_tests,
    build_case_performance,
    build_case_scopes_and_limits,
)
from loaders import DEFAULT_DATASET_DIR, DatasetStore, find_repo_root

ROOT = find_repo_root()
HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
JSON_COLUMNS = HEADER[1:7]
MONEY = Decimal("0.01")


def money(value: Decimal | float | int) -> Decimal:
    return Decimal(str(value)).quantize(MONEY, rounding=ROUND_HALF_UP)


def parse_ad_rates(question: str) -> dict[str, Decimal]:
    """Extract per-ad contribution terms such as '$22 per qualifying unit for ad_09'."""
    rates: dict[str, Decimal] = {}
    text = question or ""
    for match in re.finditer(
        r"\$([0-9][0-9,]*(?:\.[0-9]+)?)[^$;.]{0,90}?\b(ad_[0-9]+)\b", text
    ):
        amt, ad = match.group(1), match.group(2)
        rates.setdefault(ad, Decimal(amt.replace(",", "")))
    for match in re.finditer(
        r"\b(ad_[0-9]+)\b[^$;.]{0,90}?\$([0-9][0-9,]*(?:\.[0-9]+)?)", text
    ):
        ad, amt = match.group(1), match.group(2)
        rates.setdefault(ad, Decimal(amt.replace(",", "")))
    return rates


def pair_efficiency(pair: dict, objective: str, rates: dict[str, Decimal], incentive: Decimal) -> float | None:
    spend = Decimal(str(pair.get("spend_usd") or 0))
    outcomes = Decimal(str(pair.get("qualifying_outcomes") or 0))
    primary_value = pair.get("primary", {}).get("value")
    ad = pair["ad_variant_id"]
    if objective == "cost_per_outcome":
        if spend <= 0 or outcomes <= 0:
            return None
        return float(-(spend / outcomes))
    if objective == "max_confirmed_outcomes":
        if spend <= 0:
            return None
        return float(outcomes / spend)
    if objective == "net_value":
        rate = rates.get(ad)
        if rate is None and primary_value is None:
            if spend <= 0:
                return None
            return float(outcomes / spend)
        if spend <= 0 or outcomes <= 0:
            return None
        contribution = rate if rate is not None else Decimal(str(primary_value)) / outcomes
        return float((contribution - incentive) / (spend / outcomes))
    if primary_value is None:
        return None
    return float(-Decimal(str(primary_value)))


def best_candidates(performance: dict, objective: str, rates: dict[str, Decimal], incentive: Decimal) -> list[dict]:
    by_scope: dict[str, dict] = {}
    for pair in performance.get("pairs", []):
        if pair.get("ad_source") != "campaign" or not pair.get("scope_eligible"):
            continue
        if pair.get("scope_max_spend_usd") is not None and Decimal(str(pair["scope_max_spend_usd"])) <= 0:
            continue
        secondary = pair.get("secondary", {})
        if secondary.get("meets_limit") is not True:
            continue
        limit = pair.get("ad_limit") or {}
        if limit.get("remaining_capacity") is not None and limit.get("remaining_capacity") <= 0:
            continue
        if limit.get("max_spend_usd") is not None and Decimal(str(limit["max_spend_usd"])) <= 0:
            continue
        score = pair_efficiency(pair, objective, rates, incentive)
        if score is None:
            continue
        current = by_scope.get(pair["scope_id"])
        if current is None or score > current["_score"]:
            by_scope[pair["scope_id"]] = {**pair, "_score": score}
    return sorted(by_scope.values(), key=lambda item: item["_score"], reverse=True)


def allocate(candidates: list[dict], budget: Decimal) -> list[dict]:
    remaining = budget
    allocations: list[dict] = []
    for pair in candidates:
        if remaining <= 0:
            break
        scope_cap = pair.get("scope_max_spend_usd")
        scope_cap_dec = Decimal(str(scope_cap)) if scope_cap is not None else budget
        limit = pair.get("ad_limit") or {}
        ad_cap = limit.get("max_spend_usd")
        ad_cap_dec = Decimal(str(ad_cap)) if ad_cap is not None else None
        indivisible = bool(limit.get("is_indivisible")) or any(
            token in str(limit.get("reason", "")).lower()
            for token in ("indivisible", "no partial")
        )
        if indivisible and ad_cap_dec is not None and scope_cap_dec < ad_cap_dec:
            continue
        cap = min(scope_cap_dec, ad_cap_dec) if ad_cap_dec is not None else scope_cap_dec
        amount = money(cap if indivisible else min(cap, remaining))
        if amount <= 0:
            continue
        if indivisible and amount > remaining:
            continue
        allocations.append(
            {
                "ad_variant_id": pair["ad_variant_id"],
                "scope": {"scope_id": pair["scope_id"]},
                "allocation_usd": float(amount),
            }
        )
        remaining = money(remaining - amount)
    return allocations


def recompute_secondary(store: DatasetStore, req, ad_id: str, scope_id: str) -> dict:
    """Mirror the independent reviewer: newest settled report per delivery wins."""
    numerator = 0
    denominator = 0
    pending = False
    for delivery in store.deliveries_by_pair.get((scope_id, ad_id), []):
        delivery_date = delivery.delivery_date
        if delivery_date is not None and delivery_date > req.as_of:
            continue
        settled = None
        pending_rec = None
        for report in store.secondary_by_delivery.get(delivery.delivery_id, []):
            if report.metric != req.secondary_metric:
                continue
            if report.reported_on is None or report.reported_on > req.as_of:
                continue
            key = (report.reported_on, report.report_id)
            if report.numerator is not None and report.denominator is not None:
                if settled is None or key >= settled[0]:
                    settled = (key, report.numerator, report.denominator)
            elif report.settles_on is not None and report.settles_on > req.as_of:
                if pending_rec is None or key >= pending_rec:
                    pending_rec = key
        if settled is not None and pending_rec is not None and settled[0] >= pending_rec:
            pending_rec = None
        if settled is not None:
            numerator += settled[1]
            denominator += settled[2]
        if pending_rec is not None:
            pending = True
    value = None
    ratio = None
    status = "unavailable"
    if denominator > 0:
        ratio = Decimal(numerator) / Decimal(denominator) * Decimal(100)
        value = float(ratio.quantize(MONEY, rounding=ROUND_HALF_UP))
        status = "partial_window" if pending else "confirmed"
    elif pending:
        status = "pending"
    limit = Decimal(str(req.secondary_limit_pct))
    meets = None
    if ratio is not None:
        if req.secondary_operator == "<=":
            meets = ratio <= limit
        elif req.secondary_operator == ">=":
            meets = ratio >= limit
    return {
        "name": req.secondary_metric,
        "value": value,
        "unit": "percent",
        "status": status,
        "operator": req.secondary_operator,
        "limit": float(limit),
        "meets_limit": meets,
        "numerator": numerator if denominator > 0 else None,
        "denominator": denominator if denominator > 0 else None,
    }


def main() -> None:
    requests_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dataset" / "marketing_requests.csv"
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "output.csv"
    store = DatasetStore(DEFAULT_DATASET_DIR)
    client = SimpleNamespace(provider="offline", model="offline-deterministic")
    agent = CampaignAgent(store, client=client)
    rows = []
    for req in store.load_requests(requests_path):
        tools = CaseTools(store, req)
        tools.performance = build_case_performance(store, req)
        tools.scopes = build_case_scopes_and_limits(store, req)
        tools.comparisons = build_case_ab_tests(store, req)
        budget = money(req.budget_usd)
        incentive = Decimal(str(req.incentive_cost_usd or 0))
        rates = parse_ad_rates(req.question)
        candidates = best_candidates(tools.performance or {}, req.objective, rates, incentive)
        allocations = allocate(candidates, budget)
        allocation_total = sum((Decimal(str(a["allocation_usd"])) for a in allocations), Decimal(0))
        unallocated = money(budget - allocation_total)

        decision_metrics = agent._metric_output(tools.performance)
        for entry in decision_metrics:
            entry["secondary"] = recompute_secondary(
                store, req, entry["ad_variant_id"], entry["scope"]["scope_id"]
            )
        if req.objective == "net_value":
            for entry in decision_metrics:
                if entry.get("qualifying_outcomes") is None:
                    continue
                ad = entry["ad_variant_id"]
                rate = rates.get(ad)
                if rate is None and req.outcome_value_usd is None:
                    continue
                outcome_value = (
                    Decimal(str(req.outcome_value_usd)) if req.outcome_value_usd is not None else rate
                )
                spend = Decimal(str(entry.get("spend_usd") or 0))
                outcomes = Decimal(str(entry["qualifying_outcomes"]))
                net = outcomes * (outcome_value - incentive) - spend
                prev_status = (entry.get("primary") or {}).get("status")
                entry["primary"] = {
                    "name": "net_value",
                    "value": float(money(net)),
                    "unit": "USD",
                    "status": prev_status if prev_status in ("confirmed", "partial_window") else "confirmed",
                }

        retrieved = {req.case_id, req.campaign_id}
        if tools.performance:
            retrieved.update(tools._performance_ids(tools.performance))
        for scope in (tools.scopes or {}).get("scopes", []):
            if scope.get("scope_id"):
                retrieved.add(str(scope["scope_id"]))
            for limit in scope.get("ad_limits", []):
                if limit.get("limit_id"):
                    retrieved.add(str(limit["limit_id"]))
        for pair in candidates:
            limit = pair.get("ad_limit") or {}
            if limit.get("limit_id"):
                retrieved.add(str(limit["limit_id"]))

        comparisons = []
        if tools.comparisons:
            requested = []
            as_of = req.as_of
            for comparison in tools.comparisons.get("comparisons", []):
                reported = comparison.get("reported_on")
                if reported and str(reported) > as_of.isoformat():
                    continue
                if len(comparison.get("arms", [])) < 2:
                    continue
                requested.append(
                    {"status": "analyzed", "comparison_id": comparison["comparison_id"]}
                )
            comparisons = agent._canonical_comparisons(
                requested, tools.comparisons, float(unallocated)
            )
            for comparison in comparisons:
                retrieved.add(comparison["comparison_id"])

        if allocations:
            funds = ", ".join(
                f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']:.2f})"
                for a in allocations
            )
            rationale = (
                f"Fund {funds} because those placements have the strongest verified "
                f"{req.objective.replace('_', ' ')} performance among eligible scopes that "
                f"meet the {req.secondary_metric} limit of {req.secondary_limit_pct}%. "
                f"${unallocated:.2f} is left unallocated because remaining eligible caps "
                f"or evidence were insufficient."
            )
        else:
            rationale = (
                f"No rollout is funded: no eligible placement has confirmed performance that "
                f"meets the {req.secondary_metric} limit of {req.secondary_limit_pct}% by "
                f"{req.as_of.isoformat()}, so the full ${budget:.2f} is left unallocated."
            )

        rows.append(
            {
                "case_id": req.case_id,
                "allocations_json": allocations,
                "unallocated_budget_usd": float(unallocated),
                "decision_metrics_json": decision_metrics,
                "creative_recommendations_json": [],
                "comparisons_json": comparisons,
                "evidence_refs_json": agent._auto_evidence_refs(req, tools, [], retrieved),
                "rationale": rationale,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            serialized = dict(row)
            for key in JSON_COLUMNS:
                serialized[key] = json.dumps(
                    serialized[key], ensure_ascii=False, separators=(",", ":")
                )
            writer.writerow(serialized)
    print(f"wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
