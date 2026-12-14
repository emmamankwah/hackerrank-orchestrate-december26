#!/usr/bin/env python3
"""Independent trace auditor. Cross-checks per-case agent traces against output.csv.

Does not import pipeline or evaluator code. Usage:
  python code/evaluation/trace_audit.py --requests dataset/marketing_requests.csv \
    --output output.csv --traces code/evaluation/traces --report trace_audit.json
"""

import argparse
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from independent_review import pdate, to_decimal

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
MONEY_TOL = Decimal("0.02")
VALUE_TOL = Decimal("0.02")

KNOWN_TOOLS = {
    "get_campaign_brief",
    "get_case_scopes_and_limits",
    "query_performance_at_cutoff",
    "query_ab_tests",
    "query_video_segments",
    "inspect_creative_media",
    "validate_allocation",
}


def load_rows(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return {row["case_id"]: row for row in csv.DictReader(fh)}


def parse_list(row, col, issues, case_id):
    try:
        value = json.loads(row.get(col) or "[]")
    except json.JSONDecodeError as exc:
        issues.append(("FAIL", "json_parse", f"{col}: {exc}"))
        return []
    if not isinstance(value, list):
        issues.append(("FAIL", "json_type", f"{col} must be an array"))
        return []
    return value


def audit_case(case_id, request, row, trace, issues):
    def fail(code, msg):
        issues.append(("FAIL", code, msg))

    def warn(code, msg):
        issues.append(("WARN", code, msg))

    if trace.get("trace_version") != 1:
        fail("trace_version", "trace_version must be 1")
    if trace.get("case_id") != case_id:
        fail("trace_case", f"trace case_id {trace.get('case_id')} != {case_id}")
    if pdate(trace.get("as_of")) != pdate(request["as_of"]):
        fail("trace_as_of", f"trace as_of {trace.get('as_of')} != request {request['as_of']}")

    model = trace.get("model") or {}
    for key in ("provider", "name", "prompt_hash"):
        if not model.get(key):
            fail("trace_model", f"model.{key} missing")
    if not isinstance(model.get("temperature"), (int, float)):
        fail("trace_model", "model.temperature missing")
    usage = model.get("usage") or {}
    if not isinstance(usage.get("calls"), int) or usage.get("calls", 0) < 1:
        fail("trace_usage", "usage.calls must be >= 1")
    for key in ("input_tokens", "output_tokens"):
        if not isinstance(usage.get(key), int) or usage.get(key, -1) < 0:
            fail("trace_usage", f"usage.{key} must be an integer >= 0")

    calls = trace.get("tool_calls")
    if not isinstance(calls, list) or not calls:
        fail("trace_tools", "tool_calls must be a non-empty list")
        calls = []
    required_tools = {
        "get_campaign_brief",
        "get_case_scopes_and_limits",
        "query_performance_at_cutoff",
        "query_ab_tests",
        "query_video_segments",
        "validate_allocation",
    }
    called_tools = {
        str(call.get("name"))
        for call in calls
        if isinstance(call, dict) and call.get("name")
    }
    for missing_tool in sorted(required_tools - called_tools):
        fail("trace_required_tool", f"required tool {missing_tool} was not called")
    retrieved = set(trace.get("retrieved_source_ids") or [])
    for call in calls:
        name = call.get("name")
        if not name:
            fail("trace_tool_shape", f"tool call missing name: {call}")
            continue
        if name not in KNOWN_TOOLS:
            warn("trace_tool_unknown", f"unexpected tool name {name}")
        if "args" not in call:
            fail("trace_tool_shape", f"tool {name} missing args")
        for sid in call.get("source_ids") or []:
            if sid not in retrieved:
                fail("trace_retrieval", f"tool {name} returned {sid} but retrieved_source_ids omits it")

    evidence_refs = parse_list(row, "evidence_refs_json", issues, case_id)
    for ref in evidence_refs:
        sid = ref.get("source_id")
        if sid and sid not in retrieved:
            fail("trace_grounding", f"evidence {sid} cited in output but never retrieved in trace")

    final = trace.get("final") or {}
    out_allocs = {}
    for item in parse_list(row, "allocations_json", issues, case_id):
        scope = item.get("scope") or {}
        key = (item.get("ad_variant_id"), scope.get("scope_id"))
        out_allocs[key] = out_allocs.get(key, Decimal(0)) + (to_decimal(item.get("allocation_usd")) or Decimal(0))
    tr_allocs = {}
    for item in final.get("allocations") or []:
        scope_id = item.get("scope_id")
        if scope_id is None and isinstance(item.get("scope"), dict):
            scope_id = item["scope"].get("scope_id")
        key = (item.get("ad_variant_id"), scope_id)
        tr_allocs[key] = tr_allocs.get(key, Decimal(0)) + (to_decimal(item.get("allocation_usd")) or Decimal(0))
    for key in set(out_allocs) | set(tr_allocs):
        a, b = out_allocs.get(key, Decimal(0)), tr_allocs.get(key, Decimal(0))
        if abs(a - b) > MONEY_TOL:
            fail("trace_alloc_mismatch", f"{key}: output {a} vs trace {b}")

    out_unalloc = to_decimal(row.get("unallocated_budget_usd"))
    tr_unalloc = to_decimal(final.get("unallocated_budget_usd"))
    if out_unalloc is not None and tr_unalloc is not None and abs(out_unalloc - tr_unalloc) > MONEY_TOL:
        fail("trace_unalloc_mismatch", f"output {out_unalloc} vs trace {tr_unalloc}")

    trace_metrics = {}
    for entry in trace.get("metrics") or []:
        trace_metrics[(entry.get("ad_id"), entry.get("scope_id"))] = entry

    for entry in parse_list(row, "decision_metrics_json", issues, case_id):
        scope = entry.get("scope") or {}
        key = (entry.get("ad_variant_id"), scope.get("scope_id"))
        t_entry = trace_metrics.get(key)
        if t_entry is None:
            fail("trace_metric_missing", f"no trace metric for {key}")
            continue
        for kind in ("primary", "secondary"):
            stated = (entry.get(kind) or {}).get("value")
            traced = (t_entry.get(kind) or {}).get("value")
            a, b = to_decimal(stated), to_decimal(traced)
            if a is None and b is None:
                continue
            if a is None or b is None:
                fail("trace_metric_null", f"{key} {kind} value mismatch None vs {traced if a is None else stated}")
            elif abs(a - b) > VALUE_TOL:
                fail("trace_metric_mismatch", f"{key} {kind} output {a} vs trace {b}")

    validation = trace.get("allocation_validation") or {}
    if validation.get("fallback"):
        fail("agent_fallback", "agent used the fail-closed fallback plan")
    if out_allocs and not validation.get("passed"):
        fail("trace_validation", "output funds placements but trace validation did not pass")
    media_tool_ads = {
        str(call.get("args", {}).get("ad_id"))
        for call in calls
        if call.get("name") == "inspect_creative_media"
    }
    for item in parse_list(row, "creative_recommendations_json", issues, case_id):
        reference = str(item.get("reference") or "").lower()
        ad_id = item.get("ad_variant_id")
        creative_source = item.get("source_id")
        if ad_id and str(ad_id) not in retrieved:
            fail(
                "creative_ad_retrieval",
                f"creative recommendation uses {ad_id}, which is absent from retrieved_source_ids",
            )
        if creative_source and creative_source not in retrieved:
            fail(
                "creative_source_retrieval",
                f"creative source {creative_source} was not retrieved",
            )
        if reference and any(term in reference for term in ("00:", "timestamp", "image", "frame")):
            if ad_id and str(ad_id) not in media_tool_ads:
                fail(
                    "creative_media_uninspected",
                    f"creative recommendation for {ad_id} cites media but no inspect_creative_media call was recorded",
                )

    if not trace.get("cache_key"):
        warn("trace_cache_key", "cache_key missing; replay may not be byte-identical")


def run(args):
    requests = load_rows(args.requests)
    rows = load_rows(args.output)
    trace_dir = Path(args.traces)
    issues = []
    summary = {"cases": 0, "fails": 0, "warns": 0, "missing_traces": 0}

    cases = set(rows) if args.skip_missing else set(requests)
    for case_id in sorted(cases):
        if case_id not in requests:
            issues.append(("FAIL", "unknown_case", case_id, "output case not in requests"))
            continue
        path = trace_dir / f"{case_id}.json"
        if not path.exists():
            if args.skip_missing:
                continue
            summary["missing_traces"] += 1
            issues.append(("FAIL", "trace_missing", case_id, f"missing {path.name}"))
            continue
        summary["cases"] += 1
        try:
            trace = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            issues.append(("FAIL", "trace_json", case_id, f"invalid JSON: {exc}"))
            continue
        case_issues = []
        audit_case(case_id, requests[case_id], rows[case_id], trace, case_issues)
        for level, code, message in case_issues:
            issues.append((level, code, case_id, message))

    report = {
        "traces_dir": str(trace_dir),
        "output_file": str(args.output),
        "summary": summary,
        "issues": [{"level": l, "code": c, "case_id": k, "message": m} for l, c, k, m in issues],
    }
    fails = [i for i in report["issues"] if i["level"] == "FAIL"]
    warns = [i for i in report["issues"] if i["level"] == "WARN"]
    report["summary"].update({"fails": len(fails), "warns": len(warns)})
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"traces_checked={summary['cases']} missing={summary['missing_traces']} fails={len(fails)} warns={len(warns)}")
    for issue in fails[:25]:
        print(f"FAIL [{issue['code']}] {issue['case_id']}: {issue['message']}")
    if len(fails) > 25:
        print(f"... {len(fails) - 25} more fails")
    for issue in warns[:10]:
        print(f"WARN [{issue['code']}] {issue['case_id']}: {issue['message']}")
    return 1 if fails else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", default=str(DATASET / "marketing_requests.csv"))
    parser.add_argument("--output", default=str(ROOT / "output.csv"))
    parser.add_argument("--traces", default=str(ROOT / "code" / "evaluation" / "traces"))
    parser.add_argument("--report", default="")
    parser.add_argument("--skip-missing", action="store_true")
    args = parser.parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
