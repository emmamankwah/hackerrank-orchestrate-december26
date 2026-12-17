#!/usr/bin/env python3
"""Independent reviewer: recomputes hard constraints from dataset/*.sqlite.

Does not import or reuse any pipeline/evaluator helper on purpose.
Usage:
  python code/evaluation/independent_review.py \
    --requests dataset/sample_marketing_requests.csv \
    --output dataset/sample_output.csv \
    --report review_sample.json
"""

import argparse
import csv
import json
import os
import re
import sqlite3
import sys
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path


def _configure_csv_field_limit():
    limit = min(sys.maxsize, 2**31 - 1)
    while limit >= 64 * 1024 * 1024:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


_configure_csv_field_limit()

VALID_METRIC_STATUSES = {
    "confirmed",
    "pending",
    "unavailable",
    "partial_window",
    "projected",
}
_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

ROOT = next(
    (
        candidate
        for candidate in [
            Path(__file__).resolve().parent,
            *Path(__file__).resolve().parents,
        ]
        if (candidate / "dataset" / "marketing_requests.csv").is_file()
    ),
    Path(__file__).resolve().parents[2],
)
DATASET = ROOT / "dataset"

MONEY_TOL = 0.02
PCT_TOL = 0.05
VALUE_REL_TOL = 0.01

JSON_COLS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]

EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def pdate(value):
    if value is None or value == "":
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def to_decimal(value):
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().replace(",", "")
    if text == "":
        return None
    try:
        result = Decimal(text)
    except InvalidOperation:
        return None
    return result if result.is_finite() else None


def _norm_abs_path(path):
    text = os.path.abspath(str(path))
    if text.startswith("\\\\?\\"):
        text = text[4:]
    return os.path.normcase(text)


def safe_trace_path(trace_dir, case_id):
    if (
        not isinstance(case_id, str)
        or not (1 <= len(case_id) <= 128)
        or not _SAFE_CASE_ID_RE.fullmatch(case_id)
        or ".." in case_id
        or case_id.endswith((".", " "))
        or case_id.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES
    ):
        return None
    root = Path(os.path.abspath(str(trace_dir)))
    candidate = root / f"{case_id}.json"
    if _norm_abs_path(candidate.parent) != _norm_abs_path(root):
        return None
    return candidate


def table(conn, sql, params=()):
    cur = conn.execute(sql, params)
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def load_db(dataset_dir, name):
    db_path = (Path(dataset_dir) / name).resolve()
    conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = None
    return conn


class Data:
    def __init__(self, dataset_dir=DATASET, requests_path=None):
        self.dataset_dir = Path(dataset_dir)
        self.requests = {}
        self.scopes = {}
        self.ads = {}
        self.deliveries = {}
        self.deliveries_by_pair = {}
        self.outcomes = {}
        self.outcomes_by_id = {}
        self.secondary = {}
        self.secondary_by_id = {}
        self.limits = {}
        self.limits_by_id = {}
        self.ab = {}
        self.segments = {}

        default_requests = self.dataset_dir / "marketing_requests.csv"
        if default_requests.is_file():
            with open(default_requests, encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    if row.get("case_id"):
                        self.requests[row["case_id"]] = row
        if requests_path is not None:
            req_file = Path(requests_path)
            if req_file.is_file():
                with open(req_file, encoding="utf-8-sig", newline="") as fh:
                    for row in csv.DictReader(fh):
                        if row.get("case_id"):
                            self.requests[row["case_id"]] = row

        conn = load_db(self.dataset_dir, "case_scopes.sqlite")
        try:
            for row in table(conn, "select * from case_scopes"):
                self.scopes[row["scope_id"]] = row
        finally:
            conn.close()

        conn = load_db(self.dataset_dir, "ads.sqlite")
        try:
            for row in table(conn, "select * from ads"):
                self.ads[row["ad_id"]] = row
        finally:
            conn.close()

        conn = load_db(self.dataset_dir, "delivery_report.sqlite")
        try:
            for row in table(conn, "select * from delivery_report"):
                self.deliveries[row["delivery_id"]] = row
                self.deliveries_by_pair.setdefault(
                    (row["scope_id"], row["ad_id"]), []
                ).append(row)
        finally:
            conn.close()

        conn = load_db(self.dataset_dir, "outcome_reports.sqlite")
        try:
            for row in table(conn, "select * from outcome_reports"):
                self.outcomes.setdefault(row["delivery_id"], []).append(row)
                self.outcomes_by_id[row["report_id"]] = row
        finally:
            conn.close()

        conn = load_db(self.dataset_dir, "secondary_reports.sqlite")
        try:
            for row in table(conn, "select * from secondary_reports"):
                self.secondary.setdefault(row["delivery_id"], []).append(row)
                self.secondary_by_id[row["report_id"]] = row
        finally:
            conn.close()

        conn = load_db(self.dataset_dir, "ad_limits.sqlite")
        try:
            for row in table(conn, "select * from ad_limits"):
                self.limits.setdefault((row["scope_id"], row["ad_id"]), []).append(row)
                self.limits_by_id[row["limit_id"]] = row
        finally:
            conn.close()

        conn = load_db(self.dataset_dir, "ab_tests.sqlite")
        try:
            for row in table(conn, "select * from ab_tests"):
                self.ab.setdefault(row["comparison_id"], []).append(row)
        finally:
            conn.close()

        conn = load_db(self.dataset_dir, "video_segment_metrics.sqlite")
        try:
            for row in table(conn, "select * from video_segment_metrics"):
                self.segments[row["segment_report_id"]] = row
        finally:
            conn.close()

    def cutoff_deliveries(self, scope, ad, as_of):
        rows = [
            r
            for r in self.deliveries_by_pair.get((scope, ad), [])
            if (d := pdate(r["delivery_date"])) is not None and d <= as_of
        ]
        return rows

    def latest_outcome(self, delivery_id, event, as_of):
        settled = None
        pending = None
        for row in self.outcomes.get(delivery_id, []):
            if row["event"] != event:
                continue
            reported = pdate(row["reported_on"])
            if reported is None or reported > as_of:
                continue
            settles = pdate(row["settles_on"])
            key = (reported, str(row.get("report_id") or ""))
            if row["count"] is not None:
                if settled is None or key >= (settled[0], settled[1]):
                    settled = (reported, str(row.get("report_id") or ""), row["count"])
            elif settles is not None and settles > as_of:
                if pending is None or key >= (pending[0], pending[1]):
                    pending = (reported, str(row.get("report_id") or ""), settles)
        if settled is not None and pending is not None:
            if (settled[0], settled[1]) >= (pending[0], pending[1]):
                pending = None
        return settled, pending

    def latest_secondary(self, delivery_id, metric, as_of):
        settled = None
        pending = None
        for row in self.secondary.get(delivery_id, []):
            if row["metric"] != metric:
                continue
            reported = pdate(row["reported_on"])
            if reported is None or reported > as_of:
                continue
            settles = pdate(row["settles_on"])
            key = (reported, str(row.get("report_id") or ""))
            if row["numerator"] is not None and row["denominator"] is not None:
                if settled is None or key >= (settled[0], settled[1]):
                    settled = (
                        reported,
                        str(row.get("report_id") or ""),
                        row["numerator"],
                        row["denominator"],
                    )
            elif settles is not None and settles > as_of:
                if pending is None or key >= (pending[0], pending[1]):
                    pending = (reported, str(row.get("report_id") or ""), settles)
        if settled is not None and pending is not None:
            if (settled[0], settled[1]) >= (pending[0], pending[1]):
                pending = None
        return settled, pending

    def effective_limit(self, scope, ad, as_of):
        best = None
        for row in self.limits.get((scope, ad), []):
            reported = pdate(row["reported_on"])
            effective = pdate(row["effective_on"])
            if reported is None or effective is None:
                continue
            if reported > as_of or effective > as_of:
                continue
            key = (effective, reported, str(row.get("limit_id") or ""))
            if best is None or key > best[0]:
                best = (key, row)
        return best[1] if best else None

def iter_source_lookup(data):
    lookup = {}
    for sid in data.requests:
        lookup[sid] = "case"
    for sid, row in data.scopes.items():
        lookup[sid] = "scope"
        if row.get("case_id"):
            lookup.setdefault(row["case_id"], "case")
    for sid in data.ads:
        lookup[sid] = "ad"
    for sid, row in data.deliveries.items():
        lookup[sid] = "delivery"
    for sid, row in data.segments.items():
        lookup[sid] = "video_segment"
    for rows in data.outcomes.values():
        for row in rows:
            lookup.setdefault(row["report_id"], "outcome_report")
    for rows in data.secondary.values():
        for row in rows:
            lookup.setdefault(row["report_id"], "secondary_report")
    for row in data.limits.values():
        for item in row:
            lookup.setdefault(item["limit_id"], "ad_limit")
    for cid in data.ab:
        lookup[cid] = "ab_test"
    for req in data.requests.values():
        lookup.setdefault(req["campaign_id"], "campaign")
    return lookup


class CaseChecker:
    def __init__(self, data, lookup):
        self.data = data
        self.lookup = lookup

    def check(self, request, row):
        issues = []
        case_id = request["case_id"]
        as_of = pdate(request["as_of"])
        budget = to_decimal(request["budget_usd"])

        def fail(code, msg):
            issues.append({"level": "FAIL", "code": code, "message": msg})

        def warn(code, msg):
            issues.append({"level": "WARN", "code": code, "message": msg})

        payload = {}
        for col in JSON_COLS:
            if col not in row or row.get(col) is None:
                fail("missing_column", f"{col} is missing")
                payload[col] = []
                continue
            parsed_ok = False
            value = None
            try:
                value = json.loads(row[col])
                parsed_ok = True
            except (json.JSONDecodeError, TypeError) as exc:
                fail("json_parse", f"{col} is not valid JSON: {exc}")
            if parsed_ok and not isinstance(value, list):
                fail("json_type", f"{col} must be an array")
                value = None
            if isinstance(value, list) and any(not isinstance(i, dict) for i in value):
                fail("json_items", f"{col} must contain objects")
            payload[col] = value if isinstance(value, list) else []

        unallocated = to_decimal(row.get("unallocated_budget_usd"))
        if unallocated is None or unallocated < 0:
            fail("unallocated", "unallocated_budget_usd must be a non-negative number")

        scope_totals = {}
        pair_totals = {}
        funded = set()
        for item in payload["allocations_json"]:
            if not isinstance(item, dict):
                continue
            ad_id = item.get("ad_variant_id")
            scope = item.get("scope")
            scope_id = scope.get("scope_id") if isinstance(scope, dict) else None
            amount = to_decimal(item.get("allocation_usd"))
            if not isinstance(ad_id, str) or not ad_id or not isinstance(scope_id, str) or not scope_id or amount is None:
                fail("alloc_shape", f"allocation missing valid string ad/scope or numeric amount: {item}")
                continue
            row_invalid = False
            if amount <= 0:
                fail("alloc_amount", f"allocation for {ad_id}/{scope_id} must be > 0")
                row_invalid = True
            if ad_id not in self.data.ads:
                fail("alloc_ad", f"unknown ad_variant_id {ad_id}")
                row_invalid = True
            else:
                ad_row = self.data.ads[ad_id]
                if ad_row["ad_source"] != "campaign":
                    fail("alloc_peer", f"{ad_id} is a peer ad, not a client campaign ad")
                    row_invalid = True
                elif ad_row["campaign_id"] != request["campaign_id"]:
                    fail(
                        "alloc_campaign",
                        f"{ad_id} belongs to {ad_row['campaign_id']}, not {request['campaign_id']}",
                    )
                    row_invalid = True
            scope_row = self.data.scopes.get(scope_id)
            if scope_row is None:
                fail("alloc_scope", f"unknown scope_id {scope_id}")
                continue
            if scope_row["case_id"] != case_id:
                fail("alloc_case", f"scope {scope_id} belongs to {scope_row['case_id']}, not {case_id}")
                row_invalid = True
            if scope_row["eligible"] != 1:
                fail("alloc_eligible", f"scope {scope_id} is not eligible")
                row_invalid = True
            if row_invalid:
                continue
            funded.add((ad_id, scope_id))
            scope_totals[scope_id] = scope_totals.get(scope_id, Decimal(0)) + amount
            pair_totals[(scope_id, ad_id)] = pair_totals.get((scope_id, ad_id), Decimal(0)) + amount

        for scope_id, stotal in scope_totals.items():
            scope_row = self.data.scopes.get(scope_id)
            if scope_row and scope_row.get("max_spend_usd") is not None:
                cap = to_decimal(scope_row["max_spend_usd"])
                if cap is not None:
                    if cap == 0 and stotal > 0:
                        fail("scope_cap", f"{scope_id} allocated {stotal} > cap {cap}")
                    elif cap > 0 and stotal > cap + Decimal(str(MONEY_TOL)):
                        fail("scope_cap", f"{scope_id} allocated {stotal} > cap {cap}")

        for (scope_id, ad_id), ptotal in pair_totals.items():
            limit = self.data.effective_limit(scope_id, ad_id, as_of) if as_of else None
            if limit is not None:
                if limit.get("max_spend_usd") is not None:
                    cap = to_decimal(limit["max_spend_usd"])
                    if cap is not None:
                        if cap == 0 and ptotal > 0:
                            fail("ad_limit", f"{ad_id}/{scope_id} allocated {ptotal} > ad limit {cap}")
                        elif cap > 0 and ptotal > cap + Decimal(str(MONEY_TOL)):
                            fail("ad_limit", f"{ad_id}/{scope_id} allocated {ptotal} > ad limit {cap}")
                        reason = str(limit.get("reason", "")).lower()
                        if "indivisible" in reason or "no partial" in reason:
                            if ptotal > 0 and abs(ptotal - cap) > Decimal(str(MONEY_TOL)):
                                fail("indivisible", f"{ad_id}/{scope_id} indivisible cap {cap}, got {ptotal}")
                if limit.get("remaining_capacity") is not None and limit["remaining_capacity"] <= 0:
                    fail("capacity", f"{ad_id}/{scope_id} has remaining_capacity {limit['remaining_capacity']}")

        if budget is not None:
            total = sum(
                (to_decimal(i.get("allocation_usd")) or Decimal(0))
                for i in payload["allocations_json"]
                if isinstance(i, dict)
            )
            if unallocated is not None:
                if abs(total + unallocated - budget) > Decimal(str(MONEY_TOL)):
                    fail("budget", f"allocations {total} + unallocated {unallocated} != budget {budget}")
            else:
                fail("budget", "cannot reconcile budget without unallocated_budget_usd")

        req_secondary = request.get("secondary_metric")
        req_operator = request.get("secondary_operator")
        req_limit = to_decimal(request.get("secondary_limit_pct"))

        q_low = str(request.get("question") or "").lower()
        allows_combined_projected = (
            "combined projected" in q_low
            or "account-wide combined" in q_low
            or ("fixed booking options" in q_low and "projected" in q_low)
            or ("worst-case" in q_low and "adjudicat" in q_low)
        )
        if as_of is not None and not allows_combined_projected and req_limit is not None and req_operator in ("<=", ">="):
            for (scope_id, ad_id), ptotal in pair_totals.items():
                if ptotal <= 0:
                    continue
                deliveries = self.data.cutoff_deliveries(scope_id, ad_id, as_of)
                numerator = 0
                denominator = 0
                for d in deliveries:
                    settled, _ = self.data.latest_secondary(d["delivery_id"], req_secondary, as_of)
                    if settled is not None:
                        numerator += settled[2]
                        denominator += settled[3]
                if denominator == 0:
                    fail(
                        "alloc_secondary",
                        f"funded {ad_id}/{scope_id} has no settled cutoff {req_secondary} report to establish {req_operator} {req_limit}%",
                    )
                else:
                    exact_pct = Decimal(numerator) / Decimal(denominator) * Decimal(100)
                    ok = exact_pct <= req_limit if req_operator == "<=" else exact_pct >= req_limit
                    if not ok:
                        fail(
                            "alloc_secondary",
                            f"funded {ad_id}/{scope_id} cutoff {req_secondary} {round(float(exact_pct), 2)}% ({numerator}/{denominator}) fails {req_operator} {req_limit}%",
                        )

        dm_pairs = set()
        for entry in payload["decision_metrics_json"]:
            if not isinstance(entry, dict):
                continue
            ad_id = entry.get("ad_variant_id")
            scope = entry.get("scope") or {}
            scope_id = scope.get("scope_id") if isinstance(scope, dict) else None
            primary = entry.get("primary")
            secondary = entry.get("secondary")
            if not isinstance(ad_id, str) or not ad_id or not isinstance(scope_id, str) or not scope_id:
                fail("dm_shape", f"decision metric missing valid string ad/scope: {entry}")
                continue
            if not isinstance(primary, dict) or not isinstance(secondary, dict):
                fail("dm_shape", f"decision metric missing primary/secondary object: {entry}")
                continue
            dm_pairs.add((ad_id, scope_id))
            if primary.get("name") != request.get("objective"):
                fail("dm_primary_name", f"{ad_id}/{scope_id} primary {primary.get('name')} != {request.get('objective')}")
            if primary.get("status") not in VALID_METRIC_STATUSES:
                fail("dm_primary_status", f"{ad_id}/{scope_id} invalid primary status {primary.get('status')}")
            if isinstance(primary.get("value"), bool):
                fail("primary_value", f"{ad_id}/{scope_id} primary value must not be boolean")
            if secondary.get("name") != req_secondary:
                fail("dm_secondary_name", f"{ad_id}/{scope_id} secondary {secondary.get('name')} != {req_secondary}")
            if secondary.get("unit") != "percent":
                fail("dm_secondary_unit", f"{ad_id}/{scope_id} secondary unit {secondary.get('unit')} != percent")
            if secondary.get("status") not in VALID_METRIC_STATUSES:
                fail("dm_secondary_status", f"{ad_id}/{scope_id} invalid secondary status {secondary.get('status')}")
            if isinstance(secondary.get("value"), bool):
                fail("secondary_value", f"{ad_id}/{scope_id} secondary value must not be boolean")
            if secondary.get("operator") != req_operator:
                fail("dm_secondary_operator", f"{ad_id}/{scope_id} operator {secondary.get('operator')} != {req_operator}")
            if isinstance(secondary.get("limit"), bool):
                fail("dm_secondary_limit", f"{ad_id}/{scope_id} limit must not be boolean")
            elif req_limit is not None and to_decimal(secondary.get("limit")) != req_limit:
                fail("dm_secondary_limit", f"{ad_id}/{scope_id} limit {secondary.get('limit')} != {req_limit}")
            self.check_secondary(
                request,
                ad_id,
                scope_id,
                secondary,
                as_of,
                fail,
                warn,
                primary_status=primary.get("status") if isinstance(primary, dict) else None,
            )
            self.check_primary(request, ad_id, scope_id, primary, as_of, fail, warn)

        for pair in funded - dm_pairs:
            warn("dm_missing", f"funded {pair[0]}/{pair[1]} has no decision_metrics entry")

        self.check_comparisons(request, payload, as_of, fail, warn)
        self.check_creative(payload, fail, warn)
        self.check_evidence(payload, as_of, fail, warn)

        rationale = row.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            fail("rationale", "rationale is empty")

        return issues

    def check_primary(self, request, ad_id, scope_id, primary, as_of, fail, warn):
        if as_of is None:
            fail("as_of", "request has no valid as_of")
            return
        if primary.get("status") == "projected":
            return
        deliveries = self.data.cutoff_deliveries(scope_id, ad_id, as_of)
        if not deliveries:
            if primary.get("status") not in ("unavailable", "pending"):
                warn("primary_no_delivery", f"{ad_id}/{scope_id} has no cutoff deliveries but primary status {primary.get('status')}")
            return
        spend = sum((to_decimal(d["spend_usd"]) or Decimal(0)) for d in deliveries)
        outcomes = 0
        settled_count = 0
        pending = False
        for d in deliveries:
            settled, pend = self.data.latest_outcome(d["delivery_id"], request["success_event"], as_of)
            if settled is not None:
                outcomes += settled[2]
                settled_count += 1
            if pend is not None:
                pending = True
        stated = to_decimal(primary.get("value"))
        objective = request.get("objective")

        expected = None
        if settled_count > 0:
            if objective == "cost_per_outcome":
                if outcomes > 0:
                    expected = spend / Decimal(outcomes)
            elif objective == "max_confirmed_outcomes":
                expected = Decimal(outcomes)
            elif objective == "net_value":
                value = to_decimal(request.get("outcome_value_usd"))
                incentive = to_decimal(request.get("incentive_cost_usd")) or Decimal(0)
                if value is None:
                    # Check signed per-ad contribution terms in effective ad_limit reason or question
                    limit = self.data.effective_limit(scope_id, ad_id, as_of)
                    if limit and limit.get("reason"):
                        m = re.search(
                            r"contribution\s+is\s+(-\s*\$|\$\s*-|\$)([0-9][0-9,]*(?:\.[0-9]+)?)",
                            str(limit["reason"]),
                            re.IGNORECASE,
                        )
                        if m:
                            parsed = to_decimal(m.group(2))
                            if parsed is not None:
                                value = -parsed if "-" in m.group(1) else parsed
                    if value is None:
                        q = str(request.get("question") or "")
                        ad_re = re.compile(rf"\b{re.escape(ad_id)}\b", re.IGNORECASE)
                        budget_prefix_re = re.compile(
                            r"(?:\b(?:budget|cap|caps|limit|limits|last|remaining|spend|spending|block|more|reserve|reservation|cost|fee|price)\b\s*(?:(?:is|of|at|to|for|up\s+to|=|:)\s*)*)$",
                            re.IGNORECASE,
                        )
                        budget_suffix_re = re.compile(
                            r"^\s*(?:usd\s+)?\b(?:budget|cap|caps|limit|limits|reservation|reservations|block|blocks|spend|spending|ceiling|booking|bookings|max|maximum)\b",
                            re.IGNORECASE,
                        )
                        dollar_re = re.compile(r"(-\s*\$|\$\s*-|\$)([0-9][0-9,]*(?:\.[0-9]+)?)")
                        any_ad_re = re.compile(r"\bad_\d+\b", re.IGNORECASE)

                        def _is_budget_amt(text, dpos, nend):
                            if budget_prefix_re.search(text[max(0, dpos - 28) : dpos]):
                                return True
                            return bool(budget_suffix_re.match(text[nend : nend + 28]))

                        for clause in re.split(r"(?:(?<!\d)\.(?!\d)|[;\n])+", q):
                            occ = ad_re.search(clause)
                            if not occ:
                                continue
                            after_start = occ.end()
                            next_other = None
                            for other in any_ad_re.finditer(clause, after_start):
                                if other.group(0).lower() != ad_id.lower():
                                    next_other = other
                                    break
                            after_end = next_other.start() if next_other else len(clause)
                            for m in dollar_re.finditer(clause, after_start, after_end):
                                if _is_budget_amt(clause, m.start(1), m.end(2)):
                                    continue
                                if next_other is not None:
                                    tail_to_other = clause[m.end(2) : next_other.start()]
                                    if re.search(r"\bfor\s*$", tail_to_other, re.IGNORECASE):
                                        continue
                                parsed = to_decimal(m.group(2))
                                if parsed is not None:
                                    value = -parsed if "-" in m.group(1) else parsed
                                    break
                            if value is not None:
                                break
                            before_start = 0
                            for other in any_ad_re.finditer(clause, 0, occ.start()):
                                if other.group(0).lower() != ad_id.lower():
                                    before_start = other.end()
                            before_matches = list(dollar_re.finditer(clause, before_start, occ.start()))
                            for m in reversed(before_matches):
                                if _is_budget_amt(clause, m.start(1), m.end(2)):
                                    continue
                                parsed = to_decimal(m.group(2))
                                if parsed is not None:
                                    value = -parsed if "-" in m.group(1) else parsed
                                    break
                            if value is not None:
                                break
                if value is not None:
                    expected = Decimal(outcomes) * (value - incentive) - spend
        if expected is None:
            if stated is not None:
                warn("primary_unverified", f"{ad_id}/{scope_id} primary {objective} could not be recomputed")
            return
        if stated is None:
            if not pending:
                fail("primary_missing", f"{ad_id}/{scope_id} primary should be ~{round(float(expected), 2)}")
            return
        tolerance = max(abs(float(expected)) * VALUE_REL_TOL, MONEY_TOL)
        if abs(float(stated) - float(expected)) > tolerance:
            fail("primary_value", f"{ad_id}/{scope_id} primary stated {stated} vs recomputed {round(float(expected), 2)}")

    def check_secondary(self, request, ad_id, scope_id, secondary, as_of, fail, warn, primary_status=None):
        if as_of is None:
            return
        deliveries = self.data.cutoff_deliveries(scope_id, ad_id, as_of)
        numerator = 0
        denominator = 0
        pending = False
        for d in deliveries:
            settled, pend = self.data.latest_secondary(d["delivery_id"], request["secondary_metric"], as_of)
            if settled is not None:
                numerator += settled[2]
                denominator += settled[3]
            if pend is not None:
                pending = True
        stated = to_decimal(secondary.get("value"))
        expected = (Decimal(numerator) / Decimal(denominator) * 100) if denominator else None
        sec_status = secondary.get("status")
        meets = secondary.get("meets_limit")
        self_limit = to_decimal(secondary.get("limit"))
        op = secondary.get("operator")

        if primary_status == "projected" and sec_status == "projected":
            if stated is not None and self_limit is not None and op in ("<=", ">="):
                ok = stated <= self_limit if op == "<=" else stated >= self_limit
                if meets is None or bool(meets) != bool(ok):
                    fail("secondary_verdict", f"{ad_id}/{scope_id} projected meets_limit {meets} inconsistent with {stated} {op} {self_limit}")
            return

        if expected is not None:
            if stated is None:
                fail("secondary_missing", f"{ad_id}/{scope_id} secondary should be ~{round(float(expected), 2)}")
            elif abs(float(stated) - float(expected)) > PCT_TOL:
                fail("secondary_value", f"{ad_id}/{scope_id} secondary stated {stated} vs recomputed {round(float(expected), 2)}")
            if self_limit is not None and op in ("<=", ">="):
                ok = expected <= self_limit if op == "<=" else expected >= self_limit
                if meets is None:
                    fail("secondary_verdict", f"{ad_id}/{scope_id} meets_limit is null with settled value {round(float(expected), 2)} {op} {self_limit}")
                elif bool(meets) != bool(ok):
                    fail("secondary_verdict", f"{ad_id}/{scope_id} meets_limit {meets} inconsistent with exact {round(float(expected), 4)} {op} {self_limit}")
            if stated is not None and sec_status not in ("confirmed", "partial_window"):
                warn("secondary_status", f"{ad_id}/{scope_id} status {sec_status} with settled value")
        else:
            if sec_status == "projected":
                if stated is not None and self_limit is not None and op in ("<=", ">="):
                    ok = stated <= self_limit if op == "<=" else stated >= self_limit
                    if meets is not None and bool(meets) != bool(ok):
                        fail("secondary_verdict", f"{ad_id}/{scope_id} projected meets_limit {meets} inconsistent with {stated} {op} {self_limit}")
                return
            if stated is not None:
                fail("secondary_unverified", f"{ad_id}/{scope_id} secondary {stated} but no cutoff reports")
            elif not pending and sec_status not in ("unavailable", "projected"):
                warn("secondary_status", f"{ad_id}/{scope_id} no reports; status {sec_status}")
            if pending and sec_status != "pending":
                warn("secondary_pending", f"{ad_id}/{scope_id} has pending report but status {sec_status}")

    def check_comparisons(self, request, payload, as_of, fail, warn):
        for entry in payload["comparisons_json"]:
            if not isinstance(entry, dict):
                continue
            status = entry.get("status")
            arms = entry.get("arms")
            if not isinstance(arms, list) or len(arms) < 2:
                fail("cmp_arms", f"comparison needs >=2 arms: {entry}")
            else:
                for arm in arms:
                    if not isinstance(arm, str) or not arm.strip():
                        fail("cmp_arm_type", f"comparison arm must be a non-empty string: {arm!r}")
            for key in ("varied", "held_fixed"):
                if key not in entry or not isinstance(entry[key], list):
                    warn("cmp_shape", f"comparison missing {key}: {entry}")
                else:
                    for val in entry[key]:
                        if not isinstance(val, str) or not val.strip():
                            fail("cmp_field_type", f"comparison {key} item must be a non-empty string: {val!r}")
            raw_cost = entry.get("estimated_cost_usd")
            if raw_cost is not None:
                cost_dec = None if isinstance(raw_cost, bool) else to_decimal(raw_cost)
                if cost_dec is None or cost_dec < 0:
                    fail("cmp_cost", f"comparison estimated_cost_usd must be a finite non-negative number: {raw_cost!r}")
            if status == "analyzed":
                cid = entry.get("comparison_id")
                if not isinstance(cid, str) or cid not in self.data.ab:
                    fail("cmp_id", f"unknown comparison_id {cid}")
                    continue
                rows = self.data.ab[cid]
                dates = [d for d in (pdate(r["reported_on"]) for r in rows) if d is not None]
                reported = max(dates) if dates else None
                if as_of and reported and reported > as_of:
                    fail("cmp_leak", f"comparison {cid} reported {reported} after as_of {as_of}")
                valid_arms = {r["arm_id"] for r in rows}
                if isinstance(arms, list):
                    for arm in arms:
                        if not isinstance(arm, str) or arm not in valid_arms:
                            fail("cmp_arm_id", f"arm {arm} not in {cid} (valid: {sorted(valid_arms)})")
                finding = entry.get("finding")
                if not isinstance(finding, str) or not finding.strip():
                    fail("cmp_finding", f"analyzed comparison {cid} missing string finding")
            elif status == "proposed":
                if entry.get("comparison_id") is not None:
                    fail("cmp_proposed_id", "proposed comparison must have null comparison_id")
                rule = entry.get("decision_rule")
                if not isinstance(rule, str) or not rule.strip():
                    fail("cmp_rule", "proposed comparison missing string decision_rule")
            else:
                fail("cmp_status", f"comparison status must be analyzed/proposed, got {status}")

    def check_creative(self, payload, fail, warn):
        for entry in payload["creative_recommendations_json"]:
            if not isinstance(entry, dict):
                continue
            ad_id = entry.get("ad_variant_id")
            if ad_id is not None and (not isinstance(ad_id, str) or ad_id not in self.data.ads):
                fail("creative_ad", f"unknown creative ad_variant_id {ad_id}")
            element = entry.get("element")
            if not isinstance(element, str) or not element.strip():
                fail("creative_element", f"creative recommendation missing string element: {entry}")
            proposed_change = entry.get("proposed_change")
            if not isinstance(proposed_change, str) or not proposed_change.strip():
                fail("creative_change", f"creative recommendation missing string proposed_change: {entry}")

    def check_evidence(self, payload, as_of, fail, warn):
        refs = payload["evidence_refs_json"]
        if not refs:
            warn("evidence_empty", "evidence_refs_json is empty")
        seen = set()
        for ref in refs:
            if not isinstance(ref, dict):
                continue
            sid = ref.get("source_id")
            if not isinstance(sid, str) or not sid:
                fail("evidence_shape", f"evidence ref missing valid string source_id: {ref}")
                continue
            if sid in seen:
                warn("evidence_dup", f"duplicate evidence source {sid}")
            seen.add(sid)
            detail = ref.get("detail")
            if not isinstance(detail, str):
                fail("evidence_detail", f"evidence {sid} detail must be a string")
            elif not detail.strip():
                warn("evidence_detail", f"evidence {sid} has empty detail")
            kind = self.lookup.get(sid)
            if kind is None:
                warn("evidence_unknown", f"unknown evidence source_id {sid}")
                continue
            when = None
            if kind == "delivery":
                when = pdate(self.data.deliveries[sid]["delivery_date"])
            elif kind == "outcome_report":
                row = self.data.outcomes_by_id.get(sid)
                if row is not None:
                    when = pdate(row["reported_on"])
            elif kind == "secondary_report":
                row = self.data.secondary_by_id.get(sid)
                if row is not None:
                    when = pdate(row["reported_on"])
            elif kind == "video_segment":
                when = pdate(self.data.segments[sid]["reported_on"])
            elif kind == "ab_test":
                rows = self.data.ab.get(sid, [])
                dates = [pdate(r["reported_on"]) for r in rows]
                dates = [d for d in dates if d is not None]
                when = max(dates) if dates else None
            elif kind == "ad_limit":
                row = self.data.limits_by_id.get(sid)
                if row is not None:
                    dates = [
                        d
                        for d in (pdate(row["effective_on"]), pdate(row["reported_on"]))
                        if d is not None
                    ]
                    when = max(dates) if dates else None
            if when is not None and as_of is not None and when > as_of:
                fail("evidence_leak", f"evidence {sid} dated {when} after as_of {as_of}")


def run(args):
    report = {"requests_file": str(args.requests), "output_file": str(args.output), "issues": []}
    requests = {}
    try:
        with open(args.requests, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("case_id"):
                    requests[row["case_id"]] = row
    except UnicodeDecodeError as exc:
        report["issues"].append({"level": "FAIL", "code": "csv_decode", "message": f"requests CSV UTF-8 decode error: {exc}"})
    except csv.Error as exc:
        report["issues"].append({"level": "FAIL", "code": "csv_error", "message": f"requests CSV parse error: {exc}"})

    data = Data(dataset_dir=Path(args.dataset), requests_path=Path(args.requests))
    lookup = iter_source_lookup(data)

    rows = []
    header = None
    output_read_failed = False
    try:
        with open(args.output, encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                report["issues"].append({"level": "FAIL", "code": "empty_output", "message": "output CSV is empty"})
            else:
                for row_num, r in enumerate(reader, start=2):
                    if not r:
                        continue
                    if len(r) != len(header):
                        cid = r[0] if r else ""
                        report["issues"].append({
                            "level": "FAIL",
                            "code": "csv_columns",
                            "case_id": cid,
                            "message": f"row {row_num} has {len(r)} columns, expected {len(header)}",
                        })
                        continue
                    rows.append(dict(zip(header, r)))
    except UnicodeDecodeError as exc:
        output_read_failed = True
        report["issues"].append({"level": "FAIL", "code": "csv_decode", "message": f"output CSV UTF-8 decode error: {exc}"})
    except csv.Error as exc:
        output_read_failed = True
        report["issues"].append({"level": "FAIL", "code": "csv_error", "message": f"output CSV parse error: {exc}"})

    if not output_read_failed and header is not None and header != EXPECTED_HEADER:
        report["issues"].append({"level": "FAIL", "code": "header", "message": f"header mismatch: {header}"})

    seen = []
    for row in rows:
        cid = row.get("case_id")
        if cid in seen:
            report["issues"].append({"level": "FAIL", "code": "duplicate_case", "case_id": cid, "message": "duplicate case_id"})
        seen.append(cid)

    missing = sorted(set(requests) - set(seen))
    extra = sorted(set(seen) - set(requests))
    if missing:
        report["issues"].append({"level": "FAIL", "code": "missing_cases", "message": f"missing {len(missing)} cases: {missing[:10]}"})
    if extra:
        report["issues"].append({"level": "FAIL", "code": "extra_cases", "message": f"unexpected {len(extra)} cases: {extra[:10]}"})

    checker = CaseChecker(data, lookup)
    per_case = {}
    for row in rows:
        cid = row.get("case_id")
        if cid not in requests:
            continue
        issues = checker.check(requests[cid], row)
        if cid in per_case:
            per_case[cid].append({"level": "FAIL", "code": "duplicate_case", "message": "duplicate case_id"})
            per_case[cid].extend(issues)
        else:
            per_case[cid] = list(issues)
        for issue in issues:
            report["issues"].append({**issue, "case_id": cid})

    if args.traces:
        trace_dir = Path(args.traces)
        for cid in per_case:
            trace_path = safe_trace_path(trace_dir, cid)
            if trace_path is None:
                report["issues"].append({"level": "FAIL", "code": "trace_path", "case_id": cid, "message": f"unsafe trace path for {cid!r}"})
            elif not trace_path.exists():
                report["issues"].append({"level": "WARN", "code": "trace_missing", "case_id": cid, "message": f"no trace {cid}.json"})

    fails = [i for i in report["issues"] if i["level"] == "FAIL"]
    warns = [i for i in report["issues"] if i["level"] == "WARN"]
    report["summary"] = {
        "cases": len(per_case),
        "fails": len(fails),
        "warns": len(warns),
        "cases_with_fails": sum(1 for v in per_case.values() if any(i["level"] == "FAIL" for i in v)),
        "cases_with_warns": sum(1 for v in per_case.values() if any(i["level"] == "WARN" for i in v)),
    }
    report["per_case"] = per_case

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    summary = report["summary"]
    print(f"cases={summary['cases']} fails={summary['fails']} warns={summary['warns']} "
          f"cases_with_fails={summary['cases_with_fails']} cases_with_warns={summary['cases_with_warns']}")
    for issue in fails[:25]:
        print(f"FAIL [{issue['code']}] {issue.get('case_id', '')}: {issue['message']}")
    if len(fails) > 25:
        print(f"... {len(fails) - 25} more fails")
    for issue in warns[:10]:
        print(f"WARN [{issue['code']}] {issue.get('case_id', '')}: {issue['message']}")
    return 1 if fails else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(DATASET))
    parser.add_argument("--requests", default=str(DATASET / "marketing_requests.csv"))
    parser.add_argument("--output", default=str(ROOT / "output.csv"))
    parser.add_argument("--report", default="")
    parser.add_argument("--traces", default="")
    args = parser.parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
