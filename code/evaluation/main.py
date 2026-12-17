"""Run the independent evaluator and trace auditor; write per-case verdicts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"


def _raise_csv_field_size_limit() -> None:
    limit = min(sys.maxsize, 2**31 - 1)
    while limit >= 1024 * 1024:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


_raise_csv_field_size_limit()


for candidate in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
    if (candidate / "dataset" / "marketing_requests.csv").is_file():
        ROOT = candidate
        DATASET = ROOT / "dataset"
        break


def read_csv(path: Path) -> tuple[list[str], dict[str, dict[str, str]], list[str]]:
    rows_by_case: dict[str, dict[str, str]] = {}
    duplicates: list[str] = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        for row in reader:
            cid = row.get("case_id")
            if not cid:
                continue
            if cid in rows_by_case:
                duplicates.append(cid)
            else:
                rows_by_case[cid] = row
    return header, rows_by_case, duplicates


def run_json_command(command: list[str], report_path: Path) -> tuple[int, dict[str, Any]]:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.unlink(missing_ok=True)
    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    if result.stdout:
        print(result.stdout.rstrip())
    if result.stderr:
        print(result.stderr.rstrip(), file=sys.stderr)
    if not report_path.exists():
        return result.returncode, {
            "summary": {},
            "issues": [
                {
                    "level": "FAIL",
                    "code": "evaluator_report_missing",
                    "message": f"Evaluator did not create {report_path}",
                }
            ],
        }
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return result.returncode, {
            "summary": {},
            "issues": [
                {
                    "level": "FAIL",
                    "code": "evaluator_report_invalid",
                    "message": str(exc),
                }
            ],
        }
    return result.returncode, report


def make_report(
    requests_path: Path,
    output_path: Path,
    traces_dir: Path | None,
    report_path: Path,
    reference_path: Path | None,
    scratch_dir: Path,
    dataset_dir: Path = DATASET,
) -> tuple[dict[str, Any], str]:
    global_issues: list[dict[str, str]] = []
    requests: dict[str, dict[str, str]] = {}
    output_header: list[str] = []
    output: dict[str, dict[str, str]] = {}
    output_duplicates: list[str] = []
    try:
        _, requests, _ = read_csv(requests_path)
    except (UnicodeDecodeError, csv.Error, OSError) as exc:
        global_issues.append(
            {
                "level": "FAIL",
                "code": "requests_csv_error",
                "message": f"Failed to read requests CSV: {type(exc).__name__}: {exc}",
            }
        )
    try:
        output_header, output, output_duplicates = read_csv(output_path)
    except (UnicodeDecodeError, csv.Error, OSError) as exc:
        global_issues.append(
            {
                "level": "FAIL",
                "code": "output_csv_error",
                "message": f"Failed to read output CSV: {type(exc).__name__}: {exc}",
            }
        )
    expected_header = [
        "case_id",
        "allocations_json",
        "unallocated_budget_usd",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
        "rationale",
    ]
    if output_header != expected_header:
        global_issues.append(
            {
                "level": "FAIL",
                "code": "header",
                "message": f"Output header mismatch: {output_header}",
            }
        )
    if output_duplicates:
        global_issues.append(
            {
                "level": "FAIL",
                "code": "duplicate_case",
                "message": f"Duplicate case_id rows in output CSV: {sorted(set(output_duplicates))[:10]}",
            }
        )
    missing = sorted(set(requests) - set(output))
    extra = sorted(set(output) - set(requests))
    if missing:
        global_issues.append(
            {
                "level": "FAIL",
                "code": "missing_cases",
                "message": f"Missing {len(missing)} requested cases.",
            }
        )
    if extra:
        global_issues.append(
            {
                "level": "FAIL",
                "code": "extra_cases",
                "message": f"Found {len(extra)} cases absent from the request file.",
            }
        )

    independent_json = scratch_dir / "independent_review.json"
    command = [
        sys.executable,
        str(EVALUATION_DIR / "independent_review.py"),
        "--dataset",
        str(dataset_dir),
        "--requests",
        str(requests_path),
        "--output",
        str(output_path),
        "--report",
        str(independent_json),
    ]
    if traces_dir is not None:
        command.extend(["--traces", str(traces_dir)])
    independent_rc, independent = run_json_command(command, independent_json)

    trace: dict[str, Any] = {"summary": {}, "issues": []}
    trace_rc = 0
    trace_json = scratch_dir / "trace_audit.json"
    if traces_dir is not None:
        trace_command = [
            sys.executable,
            str(EVALUATION_DIR / "trace_audit.py"),
            "--requests",
            str(requests_path),
            "--output",
            str(output_path),
            "--traces",
            str(traces_dir),
            "--report",
            str(trace_json),
        ]
        trace_rc, trace = run_json_command(trace_command, trace_json)

    independent_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for issue in independent.get("issues", []):
        if issue.get("case_id"):
            independent_by_case[str(issue["case_id"])].append(issue)
        elif issue.get("level") == "FAIL":
            global_issues.append(issue)

    trace_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for issue in trace.get("issues", []):
        if issue.get("case_id"):
            trace_by_case[str(issue["case_id"])].append(issue)
        elif issue.get("level") == "FAIL":
            global_issues.append(issue)

    reference_summary = None
    if reference_path is not None:
        _, reference_rows, _ = read_csv(reference_path)
        reference_summary = {
            "file": str(reference_path),
            "cases": len(reference_rows),
            "overlap": len(set(requests) & set(reference_rows)),
            "use": (
                "Worked plans inform evaluator development; they are not treated "
                "as an exact-output oracle."
            ),
        }

    verdicts = []
    for case_id in requests:
        issues = independent_by_case.get(case_id, []) + trace_by_case.get(case_id, [])
        if case_id not in output:
            issues = [
                *issues,
                {
                    "level": "FAIL",
                    "code": "output_missing",
                    "message": "No output row exists for this request.",
                },
            ]
        if any(item.get("level") == "FAIL" for item in global_issues):
            issues = [*issues, *global_issues]
        fails = [item for item in issues if item.get("level") == "FAIL"]
        warns = [item for item in issues if item.get("level") == "WARN"]
        status = "FAIL" if fails else ("REVIEW" if warns else "PASS")
        verdicts.append(
            {
                "case_id": case_id,
                "status": status,
                "independent_issues": independent_by_case.get(case_id, []),
                "trace_issues": trace_by_case.get(case_id, []),
            }
        )

    summary = {
        "requested_cases": len(requests),
        "output_cases": len(output),
        "pass": sum(item["status"] == "PASS" for item in verdicts),
        "review": sum(item["status"] == "REVIEW" for item in verdicts),
        "fail": sum(item["status"] == "FAIL" for item in verdicts),
        "independent_review_exit_code": independent_rc,
        "trace_audit_exit_code": trace_rc if traces_dir is not None else None,
        "global_issues": global_issues,
    }
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "requests_file": str(requests_path),
        "output_file": str(output_path),
        "traces_dir": str(traces_dir) if traces_dir else None,
        "summary": summary,
        "reference_context": reference_summary,
        "verdicts": verdicts,
    }

    lines = [
        "# Evaluation",
        "",
        f"Generated at {report['generated_at_utc']}.",
        "",
        "## Summary",
        "",
        f"- Requests: {summary['requested_cases']}",
        f"- Output rows: {summary['output_cases']}",
        f"- Pass: {summary['pass']}",
        f"- Review: {summary['review']}",
        f"- Fail: {summary['fail']}",
        "- Independent review: recomputed cutoff metrics and checked evidence, scope "
        "eligibility, allocations, limits, comparisons, and budget from the supplied files.",
        (
            "- Trace audit: checked model/token metadata, retrieval source coverage, "
            "metrics, and allocation validation."
            if traces_dir is not None
            else "- Trace audit: not run because no trace directory was supplied."
        ),
        (
            f"- Worked-plan reference: {reference_summary['cases']} cases; "
            f"{reference_summary['overlap']} overlap with these requests. "
            f"{reference_summary['use']}"
            if reference_summary
            else "- Worked-plan reference: not supplied."
        ),
        "",
        "## Per-case verdicts",
        "",
    ]
    for item in verdicts:
        details = []
        for issue in [
            *item["independent_issues"],
            *item["trace_issues"],
        ]:
            details.append(
                f"{issue.get('level', 'INFO')} {issue.get('code', '')}: "
                f"{issue.get('message', '')}"
            )
        if any(i.get("level") == "FAIL" for i in global_issues):
            details.extend(
                f"FAIL {issue.get('code', '')}: {issue.get('message', '')}"
                for issue in global_issues
            )
        if not details and item["status"] == "PASS":
            details.append(
                "Independent evidence checks and trace checks passed for this case."
                if traces_dir is not None
                else "Independent evidence checks passed; trace audit was not run."
            )
        lines.append(f"- **{item['case_id']} — {item['status']}**: {'; '.join(details)}")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    json_path = report_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report, str(json_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate generated campaign plans.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument(
        "--requests", type=Path, default=DATASET / "marketing_requests.csv"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output.csv")
    parser.add_argument(
        "--traces", type=Path, default=ROOT / "challenge-artifacts" / "evaluation" / "traces"
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "challenge-artifacts" / "evaluation" / "evaluation.md",
    )
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument(
        "--scratch",
        type=Path,
        default=ROOT / "challenge-artifacts" / "evaluation" / "review-json",
    )
    parser.add_argument(
        "--without-trace-audit",
        action="store_true",
        help="Run only the independent evidence reviewer.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    traces = None if args.without_trace_audit else args.traces.resolve()
    report, json_path = make_report(
        args.requests.resolve(),
        args.output.resolve(),
        traces,
        args.report.resolve(),
        args.reference.resolve() if args.reference else None,
        args.scratch.resolve(),
        dataset_dir=args.dataset.resolve(),
    )
    print(
        f"verdicts={len(report['verdicts'])} "
        f"pass={report['summary']['pass']} "
        f"review={report['summary']['review']} "
        f"fail={report['summary']['fail']}"
    )
    print(f"Markdown report: {args.report.resolve()}")
    print(f"JSON report: {json_path}")
    return 1 if report["summary"]["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
