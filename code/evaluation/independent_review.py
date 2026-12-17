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
import re
import sqlite3
import sys
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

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
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if text == "":
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def table(conn, sql, params=()):
    cur = conn.execute(sql, params)
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def load_db(name):
    conn = sqlite3.connect(f"file:{DATASET / name}?mode=ro", uri=True)
    conn.row_factory = None
    return conn


class Data:
    def __init__(self):
        self.requests = {}
        self.scopes = {}
        self.ads = {}
        self.deliveries = {}
        self.deliveries_by_pair = {}
        self.outcomes = {}
        self.secondary = {}
        self.limits = {}
        self.ab = {}
        self.segments = {}

        with open(DATASET / "marketing_requests.csv", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                self.requests[row["case_id"]] = row

        conn = load_db("case_scopes.sqlite")
        for row in table(conn, "select * from case_scopes"):
            self.scopes[row["scope_id"]] = row
        conn.close()

        conn = load_db("ads.sqlite")
        for row in table(conn, "select * from ads"):
            self.ads[row["ad_id"]] = row
        conn.close()

        conn = load_db("delivery_report.sqlite")
        for row in table(conn, "select * from delivery_report"):
            self.deliveries[row["delivery_id"]] = row
            self.deliveries_by_pair.setdefault(
                (row["scope_id"], row["ad_id"]), []
            ).append(row)
        conn.close()

        conn = load_db("outcome_reports.sqlite")
        for row in table(conn, "select * from outcome_reports"):
            self.outcomes.setdefault(row["delivery_id"], []).append(row)
        conn.close()

        conn = load_db("secondary_reports.sqlite")
        for row in table(conn, "select * from secondary_reports"):
            self.secondary.setdefault(row["delivery_id"], []).append(row)
        conn.close()

        conn = load_db("ad_limits.sqlite")
        for row in table(conn, "select * from ad_limits"):
            self.limits.setdefault((row["scope_id"], row["ad_id"]), []).append(row)
        conn.close()

        conn = load_db("ab_tests.sqlite")
        for row in table(conn, "select * from ab_tests"):
            self.ab.setdefault(row["comparison_id"], []).append(row)
        conn.close()

        conn = load_db("video_segment_metrics.sqlite")
        for row in table(conn, "select * from video_segment_metrics"):
            self.segments[row["segment_report_id"]] = row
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
            if row["count"] is not None:
                if settled is None or reported >= settled[0]:
                    settled = (reported, row["count"])
            elif settles is not None and settles > as_of:
                if pending is None or reported >= pending[0]:
                    pending = (reported, settles)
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
            if row["numerator"] is not None and row["denominator"] is not None:
                if settled is None or reported >= settled[0]:
                    settled = (reported, row["numerator"], row["denominator"])
            elif settles is not None and settles > as_of:
                if pending is None or reported >= pending[0]:
                    pending = (reported, settles)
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
            key = (effective, reported)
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
            try:
                value = json.loads(row[col])
            except (json.JSONDecodeError, TypeError) as exc:
                fail("json_parse", f"{col} is not valid JSON: {exc}")
                value = None
            if value is not None and not isinstance(value, list):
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
        for item in payload["allocations_json"]:
            ad_id = item.get("ad_variant_id")
            scope = item.get("scope")
            scope_id = scope.get("scope_id") if isinstance(scope, dict) else None
            amount = to_decimal(item.get("allocation_usd"))
            if ad_id is None or scope_id is None or amount is None:
                fail("alloc_shape", f"allocation missing ad/scope/amount: {item}")
                continue
            if amount <= 0:
                fail("alloc_amount", f"allocation for {ad_id}/{scope_id} must be > 0")
            if ad_id not in self.data.ads:
                fail("alloc_ad", f"unknown ad_variant_id {ad_id}")
            elif self.data.ads[ad_id]["ad_source"] != "campaign":
                warn("alloc_peer", f"{ad_id} is a peer ad, not a client campaign ad")
            scope_row = self.data.scopes.get(scope_id)
            if scope_row is None:
                fail("alloc_scope", f"unknown scope_id {scope_id}")
                continue
            if scope_row["case_id"] != case_id:
                fail("alloc_case", f"scope {scope_id} belongs to {scope_row['case_id']}, not {case_id}")
            if scope_row["eligible"] != 1:
                fail("alloc_eligible", f"scope {scope_id} is not eligible")
            if scope_row.get("max_spend_usd") is not None:
                cap = to_decimal(scope_row["max_spend_usd"])
                scope_totals[scope_id] = scope_totals.get(scope_id, Decimal(0)) + amount
                if scope_totals[scope_id] > cap + Decimal(str(MONEY_TOL)):
                    fail("scope_cap", f"{scope_id} allocated {scope_totals[scope_id]} > cap {cap}")
            limit = self.data.effective_limit(scope_id, ad_id, as_of) if as_of else None
            if limit is not None:
                if limit.get("max_spend_usd") is not None:
                    cap = to_decimal(limit["max_spend_usd"])
                    pair_totals[(scope_id, ad_id)] = pair_totals.get((scope_id, ad_id), Decimal(0)) + amount
                    if pair_totals[(scope_id, ad_id)] > cap + Decimal(str(MONEY_TOL)):
                        fail("ad_limit", f"{ad_id}/{scope_id} allocated {pair_totals[(scope_id, ad_id)]} > ad limit {cap}")
                    reason = str(limit.get("reason", "")).lower()
                    if "indivisible" in reason or "no partial" in reason:
                        if amount != cap and abs(amount - cap) > Decimal(str(MONEY_TOL)):
                            fail("indivisible", f"{ad_id}/{scope_id} indivisible cap {cap}, got {amount}")
                if limit.get("remaining_capacity") is not None and limit["remaining_capacity"] == 0:
                    fail("capacity", f"{ad_id}/{scope_id} has remaining_capacity 0")

        if budget is not None:
            total = sum((to_decimal(i.get("allocation_usd")) or Decimal(0)) for i in payload["allocations_json"])
            if unallocated is not None:
                if abs(total + unallocated - budget) > Decimal(str(MONEY_TOL)):
                    fail("budget", f"allocations {total} + unallocated {unallocated} != budget {budget}")
            else:
                fail("budget", "cannot reconcile budget without unallocated_budget_usd")

        funded = set()
        for item in payload["allocations_json"]:
            scope = item.get("scope") or {}
            funded.add((item.get("ad_variant_id"), scope.get("scope_id")))

        dm_pairs = set()
        req_secondary = request.get("secondary_metric")
        req_operator = request.get("secondary_operator")
        req_limit = to_decimal(request.get("secondary_limit_pct"))
        for entry in payload["decision_metrics_json"]:
            ad_id = entry.get("ad_variant_id")
            scope = entry.get("scope") or {}
            scope_id = scope.get("scope_id") if isinstance(scope, dict) else None
            primary = entry.get("primary") or {}
            secondary = entry.get("secondary") or {}
            if not ad_id or not scope_id:
                fail("dm_shape", f"decision metric missing ad/scope: {entry}")
                continue
            dm_pairs.add((ad_id, scope_id))
            if secondary.get("name") != req_secondary:
                fail("dm_secondary_name", f"{ad_id}/{scope_id} secondary {secondary.get('name')} != {req_secondary}")
            if secondary.get("operator") != req_operator:
                fail("dm_secondary_operator", f"{ad_id}/{scope_id} operator {secondary.get('operator')} != {req_operator}")
            if req_limit is not None and to_decimal(secondary.get("limit")) != req_limit:
                fail("dm_secondary_limit", f"{ad_id}/{scope_id} limit {secondary.get('limit')} != {req_limit}")
            self.check_secondary(request, ad_id, scope_id, secondary, as_of, fail, warn)
            self.check_primary(request, ad_id, scope_id, primary, as_of, fail, warn)

        for pair in funded - dm_pairs:
            warn("dm_missing", f"funded {pair[0]}/{pair[1]} has no decision_metrics entry")

        self.check_comparisons(request, payload, as_of, fail, warn)
        self.check_creative(payload, fail, warn)
        self.check_evidence(payload, as_of, fail, warn)

        rationale = (row.get("rationale") or "").strip()
        if not rationale:
            fail("rationale", "rationale is empty")

        return issues

    def check_primary(self, request, ad_id, scope_id, primary, as_of, fail, warn):
        if as_of is None:
            fail("as_of", "request has no valid as_of")
            return
        deliveries = self.data.cutoff_deliveries(scope_id, ad_id, as_of)
        if not deliveries:
            if primary.get("status") not in ("unavailable", "pending"):
                warn("primary_no_delivery", f"{ad_id}/{scope_id} has no cutoff deliveries but primary status {primary.get('status')}")
            return
        spend = sum((to_decimal(d["spend_usd"]) or Decimal(0)) for d in deliveries)
        outcomes = 0
        pending = False
        for d in deliveries:
            settled, pend = self.data.latest_outcome(d["delivery_id"], request["success_event"], as_of)
            if settled is not None:
                outcomes += settled[1]
            elif pend is not None:
                pending = True
        stated = to_decimal(primary.get("value"))
        objective = request.get("objective")

        expected = None
        if outcomes > 0:
            if objective == "cost_per_outcome":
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
                            r"contribution\s+is\s+\$([0-9][0-9,]*(?:\.[0-9]+)?)",
                            str(limit["reason"]),
                            re.IGNORECASE,
                        )
                        if m:
                            value = to_decimal(m.group(1))
                    if value is None:
                        q = str(request.get("question") or "")
                        m = re.search(
                            rf"\$([0-9][0-9,]*(?:\.[0-9]+)?)[^$;.]{{0,90}}?\b{re.escape(ad_id)}\b",
                            q,
                        ) or re.search(
                            rf"\b{re.escape(ad_id)}\b[^$;.]{{0,90}}?\$([0-9][0-9,]*(?:\.[0-9]+)?)",
                            q,
                        )
                        if m:
                            value = to_decimal(m.group(1))
                if value is not None:
                    expected = Decimal(outcomes) * (value - incentive) - spend
        if primary.get("status") == "projected" and stated is not None:
            return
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

    def check_secondary(self, request, ad_id, scope_id, secondary, as_of, fail, warn):
        if as_of is None:
            return
        deliveries = self.data.cutoff_deliveries(scope_id, ad_id, as_of)
        numerator = 0
        denominator = 0
        pending = False
        for d in deliveries:
            settled, pend = self.data.latest_secondary(d["delivery_id"], request["secondary_metric"], as_of)
            if settled is not None:
                numerator += settled[1]
                denominator += settled[2]
            elif pend is not None:
                pending = True
        stated = to_decimal(secondary.get("value"))
        expected = (Decimal(numerator) / Decimal(denominator) * 100) if denominator else None

        if expected is not None:
            if stated is None:
                fail("secondary_missing", f"{ad_id}/{scope_id} secondary should be ~{round(float(expected), 2)}")
            elif abs(float(stated) - float(expected)) > PCT_TOL:
                fail("secondary_value", f"{ad_id}/{scope_id} secondary stated {stated} vs recomputed {round(float(expected), 2)}")
            meets = secondary.get("meets_limit")
            self_limit = to_decimal(secondary.get("limit"))
            op = secondary.get("operator")
            basis = stated if stated is not None else expected
            if self_limit is not None and op in ("<=", ">="):
                ok = basis <= self_limit if op == "<=" else basis >= self_limit
                if meets is not None and bool(meets) != bool(ok):
                    fail("secondary_verdict", f"{ad_id}/{scope_id} meets_limit {meets} inconsistent with {basis} {op} {self_limit}")
            if stated is not None and secondary.get("status") not in ("confirmed", "partial_window"):
                warn("secondary_status", f"{ad_id}/{scope_id} status {secondary.get('status')} with settled value")
        else:
            if stated is not None:
                fail("secondary_unverified", f"{ad_id}/{scope_id} secondary {stated} but no cutoff reports")
            elif not pending and secondary.get("status") not in ("unavailable", "projected"):
                warn("secondary_status", f"{ad_id}/{scope_id} no reports; status {secondary.get('status')}")
            if pending and secondary.get("status") != "pending":
                warn("secondary_pending", f"{ad_id}/{scope_id} has pending report but status {secondary.get('status')}")

    def check_comparisons(self, request, payload, as_of, fail, warn):
        for entry in payload["comparisons_json"]:
            status = entry.get("status")
            arms = entry.get("arms")
            if not isinstance(arms, list) or len(arms) < 2:
                fail("cmp_arms", f"comparison needs >=2 arms: {entry}")
            for key in ("varied", "held_fixed"):
                if key not in entry or not isinstance(entry[key], list):
                    warn("cmp_shape", f"comparison missing {key}: {entry}")
            if status == "analyzed":
                cid = entry.get("comparison_id")
                if cid not in self.data.ab:
                    fail("cmp_id", f"unknown comparison_id {cid}")
                    continue
                rows = self.data.ab[cid]
                reported = max((pdate(r["reported_on"]) for r in rows), default=None)
                if as_of and reported and reported > as_of:
                    fail("cmp_leak", f"comparison {cid} reported {reported} after as_of {as_of}")
                valid_arms = {r["arm_id"] for r in rows}
                for arm in arms:
                    if arm not in valid_arms:
                        fail("cmp_arm_id", f"arm {arm} not in {cid} (valid: {sorted(valid_arms)})")
                if not (entry.get("finding") or "").strip():
                    fail("cmp_finding", f"analyzed comparison {cid} missing finding")
            elif status == "proposed":
                if entry.get("comparison_id") is not None:
                    fail("cmp_proposed_id", "proposed comparison must have null comparison_id")
                if not (entry.get("decision_rule") or "").strip():
                    fail("cmp_rule", "proposed comparison missing decision_rule")
            else:
                fail("cmp_status", f"comparison status must be analyzed/proposed, got {status}")

    def check_creative(self, payload, fail, warn):
        for entry in payload["creative_recommendations_json"]:
            ad_id = entry.get("ad_variant_id")
            if ad_id is not None and ad_id not in self.data.ads:
                fail("creative_ad", f"unknown creative ad_variant_id {ad_id}")
            if not (entry.get("element") or "").strip():
                fail("creative_element", f"creative recommendation missing element: {entry}")
            if not (entry.get("proposed_change") or "").strip():
                fail("creative_change", f"creative recommendation missing proposed_change: {entry}")

    def check_evidence(self, payload, as_of, fail, warn):
        refs = payload["evidence_refs_json"]
        if not refs:
            warn("evidence_empty", "evidence_refs_json is empty")
        seen = set()
        for ref in refs:
            sid = ref.get("source_id")
            if not sid:
                fail("evidence_shape", f"evidence ref missing source_id: {ref}")
                continue
            if sid in seen:
                warn("evidence_dup", f"duplicate evidence source {sid}")
            seen.add(sid)
            if not (ref.get("detail") or "").strip():
                warn("evidence_detail", f"evidence {sid} has empty detail")
            kind = self.lookup.get(sid)
            if kind is None:
                warn("evidence_unknown", f"unknown evidence source_id {sid}")
                continue
            when = None
            if kind == "delivery":
                when = pdate(self.data.deliveries[sid]["delivery_date"])
            elif kind == "outcome_report":
                for rows in self.data.outcomes.values():
                    for row in rows:
                        if row["report_id"] == sid:
                            when = pdate(row["reported_on"])
                            break
                    if when is not None:
                        break
            elif kind == "secondary_report":
                for rows in self.data.secondary.values():
                    for row in rows:
                        if row["report_id"] == sid:
                            when = pdate(row["reported_on"])
                            break
                    if when is not None:
                        break
            elif kind == "video_segment":
                when = pdate(self.data.segments[sid]["reported_on"])
            elif kind == "ab_test":
                rows = self.data.ab.get(sid, [])
                dates = [pdate(r["reported_on"]) for r in rows]
                dates = [d for d in dates if d is not None]
                when = max(dates) if dates else None
            elif kind == "ad_limit":
                for rows in self.data.limits.values():
                    for row in rows:
                        if row["limit_id"] == sid:
                            when = pdate(row["effective_on"])
                            break
                    if when is not None:
                        break
            if when is not None and as_of is not None and when > as_of:
                fail("evidence_leak", f"evidence {sid} dated {when} after as_of {as_of}")


def run(args):
    data = Data()
    lookup = iter_source_lookup(data)

    requests = {}
    with open(args.requests, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            requests[row["case_id"]] = row

    with open(args.output, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [dict(zip(header, r)) for r in reader if r]

    report = {"requests_file": str(args.requests), "output_file": str(args.output), "issues": []}

    if header != EXPECTED_HEADER:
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
        per_case[cid] = issues
        for issue in issues:
            report["issues"].append({**issue, "case_id": cid})

    if args.traces:
        trace_dir = Path(args.traces)
        for cid in per_case:
            if not (trace_dir / f"{cid}.json").exists():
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
        Path(args.report).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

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
    parser.add_argument("--requests", default=str(DATASET / "marketing_requests.csv"))
    parser.add_argument("--output", default=str(ROOT / "output.csv"))
    parser.add_argument("--report", default="")
    parser.add_argument("--traces", default="")
    args = parser.parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
