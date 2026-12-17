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
from independent_review import pdate, safe_trace_path, to_decimal


def _configure_csv_field_limit():
    limit = min(sys.maxsize, 2**31 - 1)
    while limit >= 64 * 1024 * 1024:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


_configure_csv_field_limit()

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
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return {row["case_id"]: row for row in csv.DictReader(fh) if row.get("case_id")}


def parse_list(row, col, issues, case_id):
    try:
        value = json.loads(row.get(col) or "[]")
    except (json.JSONDecodeError, TypeError) as exc:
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

    if not isinstance(trace, dict):
        fail("trace_json", "trace root must be a JSON object")
        return

    if trace.get("trace_version") != 1:
        fail("trace_version", "trace_version must be 1")
    if trace.get("case_id") != case_id:
        fail("trace_case", f"trace case_id {trace.get('case_id')} != {case_id}")
    if pdate(trace.get("as_of")) != pdate(request["as_of"]):
        fail("trace_as_of", f"trace as_of {trace.get('as_of')} != request {request['as_of']}")

    model = trace.get("model")
    if not isinstance(model, dict):
        fail("trace_model", "model must be an object")
        model = {}
    for key in ("provider", "name", "prompt_hash"):
        if not model.get(key):
            fail("trace_model", f"model.{key} missing")
    temp = model.get("temperature")
    if isinstance(temp, bool) or not isinstance(temp, (int, float)):
        fail("trace_model", "model.temperature missing")
    usage = model.get("usage")
    if not isinstance(usage, dict):
        fail("trace_usage", "model.usage must be an object")
        usage = {}
    calls_count = usage.get("calls")
    if isinstance(calls_count, bool) or not isinstance(calls_count, int) or calls_count < 1:
        fail("trace_usage", "usage.calls must be >= 1")
    for key in ("input_tokens", "output_tokens"):
        val = usage.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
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
    raw_retrieved = trace.get("retrieved_source_ids")
    retrieved = set()
    if isinstance(raw_retrieved, list):
        for sid in raw_retrieved:
            if isinstance(sid, str):
                retrieved.add(sid)
            else:
                fail("trace_retrieval", f"retrieved_source_ids contains non-string entry: {sid!r}")
    elif raw_retrieved is not None:
        fail("trace_retrieval", "retrieved_source_ids must be a list")
    for call in calls:
        if not isinstance(call, dict):
            fail("trace_tool_shape", f"tool call must be an object: {call}")
            continue
        name = call.get("name")
        if not isinstance(name, str) or not name:
            fail("trace_tool_shape", f"tool call missing valid string name: {call}")
            continue
        if name not in KNOWN_TOOLS:
            warn("trace_tool_unknown", f"unexpected tool name {name}")
        if "args" not in call:
            fail("trace_tool_shape", f"tool {name} missing args")
        sids = call.get("source_ids")
        if sids is not None and not isinstance(sids, list):
            fail("trace_tool_shape", f"tool {name} source_ids must be a list")
        else:
            for sid in sids or []:
                if not isinstance(sid, str):
                    fail("trace_tool_shape", f"tool {name} returned non-string source_id: {sid!r}")
                elif sid not in retrieved:
                    fail("trace_retrieval", f"tool {name} returned {sid} but retrieved_source_ids omits it")

    evidence_refs = parse_list(row, "evidence_refs_json", issues, case_id)
    for ref in evidence_refs:
        if not isinstance(ref, dict):
            fail("json_items", f"evidence_refs_json item must be an object: {ref}")
            continue
        sid = ref.get("source_id")
        if sid is not None and not isinstance(sid, str):
            fail("json_items", f"evidence_refs_json source_id must be a string: {sid!r}")
            continue
        if sid and sid not in retrieved:
            fail("trace_grounding", f"evidence {sid} cited in output but never retrieved in trace")

    final = trace.get("final")
    if not isinstance(final, dict):
        fail("trace_final", "trace final must be an object")
        final = {}
    out_allocs = {}
    for item in parse_list(row, "allocations_json", issues, case_id):
        if not isinstance(item, dict):
            fail("json_items", f"allocations_json item must be an object: {item}")
            continue
        ad_id = item.get("ad_variant_id")
        scope = item.get("scope")
        scope_id = scope.get("scope_id") if isinstance(scope, dict) else None
        if not isinstance(ad_id, str) or not isinstance(scope_id, str):
            fail("json_items", f"allocations_json item missing string ad_variant_id/scope_id: {item}")
            continue
        key = (ad_id, scope_id)
        out_allocs[key] = out_allocs.get(key, Decimal(0)) + (to_decimal(item.get("allocation_usd")) or Decimal(0))
    tr_allocs = {}
    final_allocs = final.get("allocations")
    if final_allocs is not None and not isinstance(final_allocs, list):
        fail("trace_final", "trace final.allocations must be a list")
        final_allocs = []
    for item in final_allocs or []:
        if not isinstance(item, dict):
            fail("trace_final", f"trace final.allocations item must be an object: {item}")
            continue
        ad_id = item.get("ad_variant_id")
        scope_id = item.get("scope_id")
        if scope_id is None and isinstance(item.get("scope"), dict):
            scope_id = item["scope"].get("scope_id")
        if not isinstance(ad_id, str) or not isinstance(scope_id, str):
            fail("trace_final", f"trace final.allocations item missing string ad_variant_id/scope_id: {item}")
            continue
        key = (ad_id, scope_id)
        tr_allocs[key] = tr_allocs.get(key, Decimal(0)) + (to_decimal(item.get("allocation_usd")) or Decimal(0))
    for key in set(out_allocs) | set(tr_allocs):
        a, b = out_allocs.get(key, Decimal(0)), tr_allocs.get(key, Decimal(0))
        if abs(a - b) > MONEY_TOL:
            fail("trace_alloc_mismatch", f"{key}: output {a} vs trace {b}")

    out_unalloc = to_decimal(row.get("unallocated_budget_usd"))
    tr_unalloc = to_decimal(final.get("unallocated_budget_usd"))
    if (out_unalloc is None) != (tr_unalloc is None):
        fail("trace_unalloc_mismatch", f"output {out_unalloc} vs trace {tr_unalloc}")
    elif out_unalloc is not None and tr_unalloc is not None and abs(out_unalloc - tr_unalloc) > MONEY_TOL:
        fail("trace_unalloc_mismatch", f"output {out_unalloc} vs trace {tr_unalloc}")

    trace_metrics_exact = {}
    trace_metrics_pair = {}
    raw_metrics = trace.get("metrics")
    if raw_metrics is not None and not isinstance(raw_metrics, list):
        fail("trace_metrics", "trace metrics must be a list")
        raw_metrics = []
    for entry in raw_metrics or []:
        if not isinstance(entry, dict):
            fail("trace_metrics", f"trace metric entry must be an object: {entry}")
            continue
        ad_id = entry.get("ad_id")
        scope_id = entry.get("scope_id")
        if not isinstance(ad_id, str) or not isinstance(scope_id, str):
            fail("trace_metrics", f"trace metric entry missing string ad_id/scope_id: {entry}")
            continue
        prim = entry.get("primary") if isinstance(entry.get("primary"), dict) else {}
        sec = entry.get("secondary") if isinstance(entry.get("secondary"), dict) else {}
        p_status = prim.get("status") if isinstance(prim.get("status"), str) else None
        s_status = sec.get("status") if isinstance(sec.get("status"), str) else None
        pair_key = (ad_id, scope_id)
        full_key = (ad_id, scope_id, p_status, s_status)
        trace_metrics_exact[full_key] = entry
        trace_metrics_pair.setdefault(pair_key, entry)

    for entry in parse_list(row, "decision_metrics_json", issues, case_id):
        if not isinstance(entry, dict):
            fail("json_items", f"decision_metrics_json item must be an object: {entry}")
            continue
        ad_id = entry.get("ad_variant_id")
        scope = entry.get("scope")
        scope_id = scope.get("scope_id") if isinstance(scope, dict) else None
        if not isinstance(ad_id, str) or not isinstance(scope_id, str):
            fail("json_items", f"decision_metrics_json item missing string ad_variant_id/scope_id: {entry}")
            continue
        prim = entry.get("primary") if isinstance(entry.get("primary"), dict) else {}
        sec = entry.get("secondary") if isinstance(entry.get("secondary"), dict) else {}
        p_status = prim.get("status") if isinstance(prim.get("status"), str) else None
        s_status = sec.get("status") if isinstance(sec.get("status"), str) else None
        pair_key = (ad_id, scope_id)
        full_key = (ad_id, scope_id, p_status, s_status)
        t_entry = trace_metrics_exact.get(full_key) or trace_metrics_pair.get(pair_key)
        if t_entry is None:
            fail("trace_metric_missing", f"no trace metric for {pair_key}")
            continue
        for kind in ("primary", "secondary"):
            out_m = entry.get(kind) if isinstance(entry.get(kind), dict) else {}
            tr_m = t_entry.get(kind) if isinstance(t_entry.get(kind), dict) else {}
            stated = out_m.get("value")
            traced = tr_m.get("value")
            a, b = to_decimal(stated), to_decimal(traced)
            if a is None and b is None:
                continue
            if a is None or b is None:
                fail("trace_metric_null", f"{pair_key} {kind} value mismatch None vs {traced if a is None else stated}")
            elif abs(a - b) > VALUE_TOL:
                fail("trace_metric_mismatch", f"{pair_key} {kind} output {a} vs trace {b}")

    validation = trace.get("allocation_validation")
    if not isinstance(validation, dict):
        validation = {}
    if validation.get("fallback"):
        fail("agent_fallback", "agent used the fail-closed fallback plan")
    if out_allocs and not validation.get("passed"):
        fail("trace_validation", "output funds placements but trace validation did not pass")
    media_tool_ads = {
        str((call.get("args") or {}).get("ad_id"))
        for call in calls
        if isinstance(call, dict)
        and call.get("name") == "inspect_creative_media"
        and isinstance(call.get("args"), dict)
    }
    for item in parse_list(row, "creative_recommendations_json", issues, case_id):
        if not isinstance(item, dict):
            fail("json_items", f"creative_recommendations_json item must be an object: {item}")
            continue
        reference = str(item.get("reference") or "").lower()
        ad_id = item.get("ad_variant_id")
        creative_source = item.get("source_id")
        if ad_id is not None and not isinstance(ad_id, str):
            fail("json_items", f"creative_recommendations_json ad_variant_id must be a string or null: {ad_id!r}")
            ad_id = None
        if creative_source is not None and not isinstance(creative_source, str):
            fail("json_items", f"creative_recommendations_json source_id must be a string or null: {creative_source!r}")
            creative_source = None
        if ad_id and ad_id not in retrieved:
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
            if ad_id and ad_id not in media_tool_ads:
                fail(
                    "creative_media_uninspected",
                    f"creative recommendation for {ad_id} cites media but no inspect_creative_media call was recorded",
                )

    if not trace.get("cache_key"):
        warn("trace_cache_key", "cache_key missing; replay may not be byte-identical")


def run(args):
    trace_dir = Path(args.traces)
    issues = []
    summary = {"cases": 0, "fails": 0, "warns": 0, "missing_traces": 0}
    requests = {}
    rows = {}
    csv_ok = True
    try:
        requests = load_rows(args.requests)
    except (UnicodeDecodeError, csv.Error, OSError) as exc:
        csv_ok = False
        issues.append(("FAIL", "csv_error", "", f"failed to read requests CSV: {exc}"))
    try:
        rows = load_rows(args.output)
    except (UnicodeDecodeError, csv.Error, OSError) as exc:
        csv_ok = False
        issues.append(("FAIL", "csv_error", "", f"failed to read output CSV: {exc}"))

    cases = (set(rows) if args.skip_missing else set(requests)) if csv_ok else set()
    for case_id in sorted(cases):
        if case_id not in requests:
            issues.append(("FAIL", "unknown_case", case_id, "output case not in requests"))
            continue
        if case_id not in rows:
            issues.append(("FAIL", "output_missing", case_id, "requested case missing from output CSV"))
            continue
        path = safe_trace_path(trace_dir, case_id)
        if path is None:
            issues.append(("FAIL", "trace_path", case_id, f"unsafe trace path for {case_id!r}"))
            continue
        if not path.exists():
            if args.skip_missing:
                continue
            summary["missing_traces"] += 1
            issues.append(("FAIL", "trace_missing", case_id, f"missing {path.name}"))
            continue
        summary["cases"] += 1
        try:
            trace = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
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
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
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
