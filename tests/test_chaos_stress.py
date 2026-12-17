"""Beyond-capacity chaos, concurrency, scale, precision, and adversarial fuzzing tests.

All tests run in isolated temporary directories and NEVER modify production files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import importlib.util
import io
import json
import os
import random
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

import httpx
from PIL import Image
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
EVAL_DIR = CODE_DIR / "evaluation"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(EVAL_DIR) not in sys.path:
    sys.path.append(str(EVAL_DIR))

import agent as agent_mod
import creative_vision
import evidence
import independent_review
import loaders
import main as cli_main
import media
import package_submission
import schemas
import trace_audit


def _load_eval_main():
    spec = importlib.util.spec_from_file_location("eval_main_chaos", EVAL_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eval_main = _load_eval_main()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_bulk_dataset(
    base_dir: Path,
    *,
    num_cases: int,
    scopes_per_case: int = 2,
    deliveries_per_scope: int = 2,
    num_ad_limits: int = 500,
    num_ab_tests: int = 100,
) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    briefs_dir = base_dir / "campaign_briefs"
    briefs_dir.mkdir(parents=True, exist_ok=True)
    (briefs_dir / "bulk.md").write_text(
        "# Bulk Brief `campaign_1`\nQualifying event: purchase.\n", encoding="utf-8"
    )

    def _write_db(name: str, ddl: str, insert_sql: str, rows: list[tuple[Any, ...]]) -> None:
        conn = sqlite3.connect(str(base_dir / name))
        try:
            conn.execute(ddl)
            if rows:
                conn.executemany(insert_sql, rows)
            conn.commit()
        finally:
            conn.close()

    scopes: list[tuple[Any, ...]] = []
    ads = [
        ("ad_1", "campaign_1", "Primary creative copy", "Buy Now", "", "campaign", "BulkBrand"),
        ("ad_2", "campaign_1", "Variant creative copy", "Shop Now", "", "campaign", "BulkBrand"),
    ]
    deliveries: list[tuple[Any, ...]] = []
    outcomes: list[tuple[Any, ...]] = []
    secondary: list[tuple[Any, ...]] = []
    ad_limits: list[tuple[Any, ...]] = []
    ab_tests: list[tuple[Any, ...]] = []
    req_rows: list[dict[str, Any]] = []

    del_idx = 0
    out_idx = 0
    sec_idx = 0
    lim_idx = 0
    ab_idx = 0

    for c in range(1, num_cases + 1):
        cid = f"case_{c:04d}"
        req_rows.append(
            {
                "case_id": cid,
                "campaign_id": "campaign_1",
                "question": f"Allocate budget for {cid}.",
                "as_of": "2026-01-15",
                "decision_deadline": "2026-01-25",
                "budget_usd": "200",
                "objective": "cost_per_outcome",
                "success_event": "purchase",
                "outcome_value_usd": "",
                "incentive_cost_usd": "0",
                "secondary_metric": "refund_rate_pct",
                "secondary_operator": "<=",
                "secondary_limit_pct": "8",
            }
        )
        case_dids: list[str] = []
        for s in range(1, scopes_per_case + 1):
            sid = f"scope_{c:04d}_{s}"
            scopes.append(
                (sid, cid, "US", "North", "all", "Meta", "Feed", "mobile", "iOS", "en", "25-34", 1, 200.0)
            )
            if lim_idx < num_ad_limits:
                lim_idx += 1
                ad_limits.append(
                    (f"lim_{lim_idx:04d}", sid, "ad_1", 200.0, 50, "2026-01-01", "2026-01-01", "Cap 200")
                )
            for d_i in range(deliveries_per_scope):
                del_idx += 1
                did = f"delivery_{del_idx:05d}"
                ad_id = "ad_1" if d_i % 2 == 0 else "ad_2"
                deliveries.append((did, sid, "2026-01-10", 1000, 50, 10, 0, 50.0, ad_id))
                case_dids.append(did)
                # 2 outcome reports per delivery (1 funnel + 1 outcome) -> 12,000 rows for 6,000 deliveries
                out_idx += 1
                outcomes.append((f"out_{out_idx:05d}", did, "purchase", "outcome", 5, "2026-01-12", None, "verified"))
                out_idx += 1
                outcomes.append((f"out_{out_idx:05d}", did, "click_lp", "funnel", 40, "2026-01-12", None, "funnel"))
                # 2 secondary reports per delivery (1 earlier + 1 latest) -> 12,000 rows for 6,000 deliveries
                sec_idx += 1
                secondary.append((f"sec_{sec_idx:05d}", did, "refund_rate_pct", 5, 100, 7, "2026-01-11", None))
                sec_idx += 1
                secondary.append((f"sec_{sec_idx:05d}", did, "refund_rate_pct", 4, 100, 7, "2026-01-12", None))

        if ab_idx < num_ab_tests and len(case_dids) >= 2:
            ab_idx += 1
            ab_tests.append((f"cmp_{ab_idx:04d}", "arm_a", case_dids[0], "randomized", "copy", "scope", "2026-01-12"))
            ab_tests.append((f"cmp_{ab_idx:04d}", "arm_b", case_dids[1], "randomized", "copy", "scope", "2026-01-12"))

    _write_db(
        "case_scopes.sqlite",
        "CREATE TABLE case_scopes (scope_id TEXT, case_id TEXT, country TEXT, region TEXT, audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, age_band TEXT, eligible INTEGER, max_spend_usd REAL)",
        "INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        scopes,
    )
    _write_db(
        "ads.sqlite",
        "CREATE TABLE ads (ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT)",
        "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
        ads,
    )
    _write_db(
        "delivery_report.sqlite",
        "CREATE TABLE delivery_report (delivery_id TEXT, scope_id TEXT, delivery_date TEXT, impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER, spend_usd REAL, ad_id TEXT)",
        "INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)",
        deliveries,
    )
    _write_db(
        "outcome_reports.sqlite",
        "CREATE TABLE outcome_reports (report_id TEXT, delivery_id TEXT, event TEXT, stage TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)",
        "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
        outcomes,
    )
    _write_db(
        "secondary_reports.sqlite",
        "CREATE TABLE secondary_reports (report_id TEXT, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)",
        "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
        secondary,
    )
    _write_db(
        "ad_limits.sqlite",
        "CREATE TABLE ad_limits (limit_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT)",
        "INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)",
        ad_limits,
    )
    _write_db(
        "ab_tests.sqlite",
        "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)",
        "INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)",
        ab_tests,
    )
    _write_db(
        "video_segment_metrics.sqlite",
        "CREATE TABLE video_segment_metrics (segment_report_id TEXT, delivery_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT)",
        "INSERT INTO video_segment_metrics VALUES (?,?,?,?,?,?,?,?)",
        [],
    )

    with (base_dir / "marketing_requests.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(req_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(req_rows)

    return base_dir


class _FastMockCodexClient(agent_mod.CodexExecClient):
    """Thread-safe mock CodexExecClient returning deterministic valid plans with zero subprocess overhead."""

    def __init__(self, fail_case_ids: set[str] | None = None) -> None:
        self.exe = "mock-codex"
        self.explicit_model = "gpt-chaos-fast"
        self.model = "gpt-chaos-fast"
        self.provider = "codex-cli"
        self.reasoning_effort = "low"
        self.timeout_seconds = 5.0
        self._tmp_root = Path(tempfile.mkdtemp(prefix="mock-codex-"))
        self._closed = False
        self.fail_case_ids = fail_case_ids or set()

    def generate_plan_json(
        self,
        *,
        system: str,
        user_prompt: str,
        image_paths: list[Path] | None = None,
    ) -> tuple[str, dict[str, int]]:
        import re

        m_case = re.search(r"^case_id:\s*(\S+)", user_prompt, re.MULTILINE)
        cid = m_case.group(1) if m_case else "case_0001"
        if cid in self.fail_case_ids:
            raise RuntimeError(f"chaos injected failure for {cid}")
        m_scope = re.search(r'"scope_id":"([^"]+)"', user_prompt)
        sid = m_scope.group(1) if m_scope else "scope_0001_1"
        plan = {
            "allocations_json": [
                {"ad_variant_id": "ad_1", "scope": {"scope_id": sid}, "allocation_usd": 200.0}
            ],
            "unallocated_budget_usd": 0.0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": cid, "detail": "Request cutoff."}],
            "rationale": f"Funded ad_1 in {sid} for {cid}.",
        }
        return json.dumps(plan), {"input_tokens": 120, "cached_input_tokens": 40, "output_tokens": 60}


class _FastMockAnthropicClient(agent_mod.AnthropicMessagesClient):
    """Thread-safe mock AnthropicMessagesClient for high-concurrency tool_loop testing."""

    def __init__(self, *, flip_model_on_call: int | None = None) -> None:
        self.model = "claude-chaos-fast"
        self.base_url = "https://mock.anthropic.local"
        self.timeout_seconds = 5.0
        self.endpoint = "https://mock.anthropic.local/v1/messages"
        self.provider = "mock.anthropic.local"
        self.api_key = "sk-test-secret"
        self.auth_token = None
        self._closed = False
        self._lock = threading.Lock()
        self._call_counter = 0
        self.flip_model_on_call = flip_model_on_call

    def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 6000,
    ) -> dict[str, Any]:
        import re

        with self._lock:
            self._call_counter += 1
            n = self._call_counter
        model_name = (
            "claude-different-route"
            if (self.flip_model_on_call is not None and n == self.flip_model_on_call)
            else self.model
        )
        first_msg = str(messages[0]["content"])
        m_case = re.search(r"^case_id:\s*(\S+)", first_msg, re.MULTILINE)
        cid = m_case.group(1) if m_case else "case_0001"
        idx_str = cid.split("_")[-1]
        sid = f"scope_{idx_str}_1"

        plan = {
            "allocations_json": [
                {"ad_variant_id": "ad_1", "scope": {"scope_id": sid}, "allocation_usd": 200.0}
            ],
            "unallocated_budget_usd": 0.0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": cid, "detail": "Request cutoff."}],
            "rationale": f"Tool-loop plan for {cid}.",
        }
        return {
            "model": model_name,
            "usage": {"input_tokens": 100, "output_tokens": 50},
            "content": [{"type": "text", "text": json.dumps(plan)}],
        }

    def close(self) -> None:
        self._closed = True


def _make_base_row(case_id: str = "case_0001", scope_id: str = "scope_0001_1") -> dict[str, Any]:
    return {
        "case_id": case_id,
        "allocations_json": json.dumps(
            [{"ad_variant_id": "ad_1", "scope": {"scope_id": scope_id}, "allocation_usd": 200.0}]
        ),
        "unallocated_budget_usd": "0.0",
        "decision_metrics_json": json.dumps(
            [
                {
                    "ad_variant_id": "ad_1",
                    "scope": {"scope_id": scope_id},
                    "spend_usd": 50.0,
                    "qualifying_outcomes": 5,
                    "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "refund_rate_pct",
                        "value": 4.0,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 8.0,
                        "meets_limit": True,
                        "numerator": 4,
                        "denominator": 100,
                    },
                }
            ]
        ),
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": case_id, "detail": "Request."}]),
        "rationale": "Valid rationale.",
    }


def _make_base_trace(case_id: str = "case_0001", scope_id: str = "scope_0001_1") -> dict[str, Any]:
    return {
        "trace_version": 1,
        "case_id": case_id,
        "as_of": "2026-01-15",
        "model": {
            "provider": "codex-cli",
            "name": "gpt-test",
            "prompt_hash": "hash123",
            "temperature": 0,
            "usage": {"calls": 1, "input_tokens": 100, "cached_input_tokens": 10, "output_tokens": 50},
        },
        "tool_calls": [
            {"name": "get_campaign_brief", "args": {"campaign_id": "campaign_1"}, "source_ids": [case_id, "campaign_1"]},
            {"name": "get_case_scopes_and_limits", "args": {}, "source_ids": [case_id, scope_id]},
            {"name": "query_performance_at_cutoff", "args": {}, "source_ids": [case_id, "ad_1"]},
            {"name": "query_ab_tests", "args": {}, "source_ids": [case_id]},
            {"name": "query_video_segments", "args": {}, "source_ids": [case_id]},
            {"name": "validate_allocation", "args": {"allocations": []}, "source_ids": [case_id, "ad_1", scope_id]},
        ],
        "retrieved_source_ids": [case_id, "campaign_1", scope_id, "ad_1"],
        "metrics": [
            {
                "ad_id": "ad_1",
                "scope_id": scope_id,
                "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                "secondary": {
                    "name": "refund_rate_pct",
                    "value": 4.0,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 8.0,
                    "meets_limit": True,
                },
            }
        ],
        "final": {
            "allocations": [{"ad_variant_id": "ad_1", "scope_id": scope_id, "allocation_usd": 200.0}],
            "unallocated_budget_usd": 0.0,
        },
        "allocation_validation": {"passed": True, "errors": []},
        "cache_key": "ck1",
    }


# ===========================================================================
# Domain 1: Beyond-Capacity Scale & Concurrency Stress
# ===========================================================================


class TestDomain1ScaleAndCsvLimits(unittest.TestCase):
    def test_01_high_scale_1500_cases_pipeline_and_evaluation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="chaos-scale-") as tmp:
            tmp_path = Path(tmp)
            t0 = time.perf_counter()
            ds = _build_bulk_dataset(
                tmp_path / "ds",
                num_cases=1500,
                scopes_per_case=2,
                deliveries_per_scope=2,
                num_ad_limits=500,
                num_ab_tests=100,
            )
            t_build = time.perf_counter() - t0

            # 1. Run 1,500 cases with 32 workers via Codex dossier pipeline
            out_csv = tmp_path / "output_1500.csv"
            trace_dir = tmp_path / "traces_1500"
            usage_md = tmp_path / "usage_1500.md"
            codex_client = _FastMockCodexClient()
            args = argparse.Namespace(
                requests=ds / "marketing_requests.csv",
                dataset=ds,
                output=out_csv,
                traces=trace_dir,
                usage_report=usage_md,
                backend="codex",
                model="gpt-chaos-fast",
                base_url=None,
                reasoning_effort="low",
                workers=32,
                resume=False,
                vision_cache=tmp_path / "vcache.json",
                input_price_per_million=None,
                output_price_per_million=None,
                max_requests=0,
            )
            t1 = time.perf_counter()
            with (
                mock.patch.object(cli_main, "_select_client", return_value=codex_client),
                mock.patch.object(cli_main, "build_vision_cache", return_value={"assets": {}, "usage": {}}),
            ):
                rc = cli_main.run(args)
            t_codex_run = time.perf_counter() - t1
            self.assertEqual(rc, 0)

            # Verify zero stray .tmp files
            stray_tmps = list(tmp_path.rglob("*.tmp"))
            self.assertEqual(stray_tmps, [], f"Stray .tmp files left behind: {stray_tmps}")
            self.assertEqual(len(list(trace_dir.glob("*.json"))), 1500)

            # 2. Run independent_review.py directly to time it precisely
            ir_report = tmp_path / "ir_1500.json"
            t2 = time.perf_counter()
            ir_rc = independent_review.run(
                argparse.Namespace(
                    dataset=str(ds),
                    requests=str(ds / "marketing_requests.csv"),
                    output=str(out_csv),
                    report=str(ir_report),
                    traces=str(trace_dir),
                )
            )
            t_ir = time.perf_counter() - t2

            # 3. Run trace_audit.py directly to time it precisely
            ta_report = tmp_path / "ta_1500.json"
            t3 = time.perf_counter()
            ta_rc = trace_audit.run(
                argparse.Namespace(
                    requests=str(ds / "marketing_requests.csv"),
                    output=str(out_csv),
                    traces=str(trace_dir),
                    report=str(ta_report),
                    skip_missing=False,
                )
            )
            t_ta = time.perf_counter() - t3

            # 4. Also run 200-case Anthropic tool_loop with 16 workers
            anth_client = _FastMockAnthropicClient()
            out_200 = tmp_path / "output_200.csv"
            trace_200 = tmp_path / "traces_200"
            usage_200 = tmp_path / "usage_200.md"
            args_200 = argparse.Namespace(
                requests=ds / "marketing_requests.csv",
                dataset=ds,
                output=out_200,
                traces=trace_200,
                usage_report=usage_200,
                backend="anthropic",
                model="claude-chaos-fast",
                base_url=None,
                reasoning_effort="low",
                workers=16,
                resume=False,
                vision_cache=tmp_path / "vcache.json",
                input_price_per_million="5",
                output_price_per_million="25",
                max_requests=200,
            )
            t4 = time.perf_counter()
            with mock.patch.object(cli_main, "_select_client", return_value=anth_client):
                rc_200 = cli_main.run(args_200)
            t_anth_200 = time.perf_counter() - t4

            print(
                f"\n[SCALE TIMINGS] build_db={t_build:.2f}s | codex_1500(w=32)={t_codex_run:.2f}s | "
                f"independent_review_1500={t_ir:.2f}s | trace_audit_1500={t_ta:.2f}s | "
                f"anthropic_200(w=16)={t_anth_200:.2f}s",
                flush=True,
            )

            self.assertEqual(rc_200, 0)
            self.assertEqual(ir_rc, 0)
            self.assertEqual(ta_rc, 0)
            self.assertEqual(list(tmp_path.rglob("*.tmp")), [])
            self.assertLess(
                t_ir,
                15.0,
                f"independent_review.py took {t_ir:.2f}s (>15s SLA) on 1,500 cases — likely O(N*M) lookup bottleneck!",
            )

    def test_02_heavy_csv_field_size_over_256kb(self) -> None:
        with tempfile.TemporaryDirectory(prefix="chaos-bigcsv-") as tmp:
            tmp_path = Path(tmp)
            ds = _build_bulk_dataset(
                tmp_path / "ds", num_cases=1, scopes_per_case=1, deliveries_per_scope=1, num_ad_limits=0, num_ab_tests=0
            )
            out_csv = tmp_path / "big_output.csv"
            trace_dir = tmp_path / "traces"
            trace_dir.mkdir()

            big_rationale = "X" * 300_000  # 300 KB > default 131,072 byte csv.field_size_limit!
            big_refs = [
                {"source_id": "case_0001", "detail": "D" * 500}
                for _ in range(600)
            ]  # ~320 KB JSON cell!
            row = _make_base_row("case_0001", "scope_0001_1")
            row["rationale"] = big_rationale
            row["evidence_refs_json"] = json.dumps(big_refs)
            with out_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=independent_review.EXPECTED_HEADER, lineterminator="\n")
                w.writeheader()
                w.writerow(row)
            (trace_dir / "case_0001.json").write_text(
                json.dumps(_make_base_trace("case_0001", "scope_0001_1")), encoding="utf-8"
            )

            failures: list[str] = []

            # 1. independent_review.run
            try:
                independent_review.run(
                    argparse.Namespace(
                        dataset=str(ds),
                        requests=str(ds / "marketing_requests.csv"),
                        output=str(out_csv),
                        report=str(tmp_path / "ir.json"),
                        traces=str(trace_dir),
                    )
                )
            except Exception as exc:
                failures.append(f"independent_review.run crashed: {type(exc).__name__}: {exc}")

            # 2. trace_audit.run
            try:
                trace_audit.run(
                    argparse.Namespace(
                        requests=str(ds / "marketing_requests.csv"),
                        output=str(out_csv),
                        traces=str(trace_dir),
                        report=str(tmp_path / "ta.json"),
                        skip_missing=False,
                    )
                )
            except Exception as exc:
                failures.append(f"trace_audit.run crashed: {type(exc).__name__}: {exc}")

            # 3. evaluation/main.py read_csv
            try:
                eval_main.read_csv(out_csv)
            except Exception as exc:
                failures.append(f"eval_main.read_csv crashed: {type(exc).__name__}: {exc}")

            # 4. package_submission.check_output_coverage
            fake_root = tmp_path / "pkg_root"
            (fake_root / "dataset").mkdir(parents=True)
            (fake_root / "dataset" / "marketing_requests.csv").write_text(
                (ds / "marketing_requests.csv").read_text(encoding="utf-8"), encoding="utf-8"
            )
            (fake_root / "output.csv").write_text(out_csv.read_text(encoding="utf-8"), encoding="utf-8")
            fake_art = fake_root / "challenge-artifacts"
            (fake_art / "evaluation" / "traces").mkdir(parents=True)
            (fake_art / "evaluation" / "evaluation.md").write_text("# ok\n", encoding="utf-8")
            (fake_art / "evaluation" / "usage_report.md").write_text("# ok\n", encoding="utf-8")
            (fake_art / "evaluation" / "evaluation.json").write_text(
                json.dumps({"summary": {"requested_cases": 1, "fail": 0}, "verdicts": [{"case_id": "case_0001"}]}),
                encoding="utf-8",
            )
            (fake_art / "evaluation" / "traces" / "case_0001.json").write_text("{}", encoding="utf-8")
            try:
                with (
                    mock.patch.object(package_submission, "ROOT", fake_root),
                    mock.patch.object(package_submission, "ARTIFACTS", fake_art),
                ):
                    package_submission.check_output_coverage()
            except Exception as exc:
                failures.append(f"package_submission.check_output_coverage crashed: {type(exc).__name__}: {exc}")

            self.assertEqual(failures, [], "Heavy >256KB CSV field crashes:\n" + "\n".join(failures))


# ===========================================================================
# Domain 2: Windows Concurrency & Filesystem Chaos
# ===========================================================================


class TestDomain2WindowsConcurrencyAndFsChaos(unittest.TestCase):
    def test_03_concurrent_vision_cache_reader_writer_race(self) -> None:
        with tempfile.TemporaryDirectory(prefix="chaos-vcache-race-") as tmp:
            tmp_path = Path(tmp)
            ds = _build_bulk_dataset(
                tmp_path / "ds", num_cases=1, scopes_per_case=1, deliveries_per_scope=1, num_ad_limits=0, num_ab_tests=0
            )
            img_rel = "media/race/img.png"
            img_path = ds / img_rel
            img_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), (10, 200, 50)).save(img_path, format="PNG")
            sha = hashlib.sha256(img_path.read_bytes()).hexdigest()

            conn = sqlite3.connect(str(ds / "ads.sqlite"))
            try:
                conn.execute("UPDATE ads SET media_path = ? WHERE ad_id = 'ad_1'", (img_rel,))
                conn.commit()
            finally:
                conn.close()

            store = loaders.DatasetStore(ds)
            req = store.load_requests(ds / "marketing_requests.csv")[0]
            cache_path = tmp_path / "shared_vision_cache.json"

            def _make_payload(version: int) -> str:
                return (
                    json.dumps(
                        {
                            "provider": "codex-cli",
                            "model": "gpt-test",
                            "usage": {"calls": 1, "input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5},
                            "assets": {
                                img_rel: {
                                    "sha256": sha,
                                    "dimensions": "64x64",
                                    "analysis": {
                                        "visual_summary": f"VERSION_{version}",
                                        "on_screen_text": "RACE",
                                        "text_language": "en",
                                        "key_visual_elements": ["box"],
                                    },
                                }
                            },
                        }
                    )
                    + "\n"
                )

            cache_path.write_text(_make_payload(0), encoding="utf-8")

            stop_event = threading.Event()
            writer_errors: list[str] = []
            reader_errors: list[str] = []
            err_lock = threading.Lock()

            def _writer(wid: int) -> None:
                for step in range(40):
                    tmp_file: Path | None = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            mode="w",
                            encoding="utf-8",
                            newline="\n",
                            dir=cache_path.parent,
                            prefix=f".vc_{wid}_",
                            suffix=".tmp",
                            delete=False,
                        ) as fh:
                            tmp_file = Path(fh.name)
                            fh.write(_make_payload(wid * 100 + step))
                        creative_vision._atomic_replace(tmp_file, cache_path)
                        tmp_file = None
                    except Exception as exc:
                        with err_lock:
                            writer_errors.append(f"writer {wid} step {step}: {type(exc).__name__}: {exc}")
                    finally:
                        if tmp_file is not None and tmp_file.exists():
                            tmp_file.unlink(missing_ok=True)

            def _reader(rid: int) -> None:
                i = 0
                while not stop_event.is_set() and i < 120:
                    i += 1
                    try:
                        # Force real disk re-reads on every odd iteration to hit OS file contention
                        if i % 2 == 1:
                            with media._VISION_CACHE_LOCK:
                                media._VISION_CACHES.pop(cache_path.resolve(), None)
                        data = media.load_vision_cache(cache_path)
                        if img_rel not in data:
                            with err_lock:
                                reader_errors.append(
                                    f"reader {rid} iter {i}: empty/partial cache read (keys={list(data.keys())})"
                                )
                        res = media.inspect_creative_media(
                            store, req, "ad_1", include_images=False, vision_cache_path=cache_path
                        )
                        if "VERSION_" not in res["text"]:
                            with err_lock:
                                reader_errors.append(f"reader {rid} iter {i}: missing VERSION_ in output")
                    except Exception as exc:
                        with err_lock:
                            reader_errors.append(f"reader {rid} iter {i}: {type(exc).__name__}: {exc}")

            with concurrent.futures.ThreadPoolExecutor(max_workers=36) as ex:
                r_futs = [ex.submit(_reader, r) for r in range(32)]
                w_futs = [ex.submit(_writer, w) for w in range(4)]
                for wf in w_futs:
                    wf.result()
                stop_event.set()
                for rf in r_futs:
                    rf.result()

            self.assertEqual(
                writer_errors,
                [],
                f"{len(writer_errors)} writer race errors (first 5): {writer_errors[:5]}",
            )
            self.assertEqual(
                reader_errors,
                [],
                f"{len(reader_errors)} reader race errors (first 5): {reader_errors[:5]}",
            )

    def test_04_corrupt_and_hostile_media_assets(self) -> None:
        with tempfile.TemporaryDirectory(prefix="chaos-media-") as tmp:
            tmp_path = Path(tmp)
            ds = _build_bulk_dataset(
                tmp_path / "ds", num_cases=1, scopes_per_case=1, deliveries_per_scope=1, num_ad_limits=0, num_ab_tests=0
            )
            m_dir = ds / "media"
            m_dir.mkdir(parents=True, exist_ok=True)
            (tmp_path / "evil.jpg").write_bytes(b"\xff\xd8\xff\xd9")

            # Hostile media files
            (m_dir / "zero.jpg").write_bytes(b"")
            (m_dir / "zero.mp4").write_bytes(b"")
            (m_dir / "corrupt.png").write_bytes(os.urandom(256))
            (m_dir / "corrupt.mp4").write_bytes(os.urandom(512))
            Image.new("RGB", (8000, 1), (255, 0, 0)).save(m_dir / "extreme_aspect.png", format="PNG")
            Image.new("RGB", (4000, 4000), (0, 128, 255)).save(m_dir / "huge_dims.png", format="PNG")
            dup_bytes = b"shared-video-bytes-for-concurrency-test"
            for idx in range(4):
                (m_dir / f"dup_{idx}.mp4").write_bytes(dup_bytes)

            conn = sqlite3.connect(str(ds / "ads.sqlite"))
            try:
                conn.executemany(
                    "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
                    [
                        ("ad_zjpg", "campaign_1", "c", "cta", "media/zero.jpg", "campaign", "B"),
                        ("ad_zmp4", "campaign_1", "c", "cta", "media/zero.mp4", "campaign", "B"),
                        ("ad_cpng", "campaign_1", "c", "cta", "media/corrupt.png", "campaign", "B"),
                        ("ad_cmp4", "campaign_1", "c", "cta", "media/corrupt.mp4", "campaign", "B"),
                        ("ad_ext", "campaign_1", "c", "cta", "media/extreme_aspect.png", "campaign", "B"),
                        ("ad_huge", "campaign_1", "c", "cta", "media/huge_dims.png", "campaign", "B"),
                        ("ad_trav", "campaign_1", "c", "cta", "../evil.jpg", "campaign", "B"),
                        ("ad_dup0", "campaign_1", "c", "cta", "media/dup_0.mp4", "campaign", "B"),
                        ("ad_dup1", "campaign_1", "c", "cta", "media/dup_1.mp4", "campaign", "B"),
                        ("ad_dup2", "campaign_1", "c", "cta", "media/dup_2.mp4", "campaign", "B"),
                        ("ad_dup3", "campaign_1", "c", "cta", "media/dup_3.mp4", "campaign", "B"),
                    ],
                )
                conn.commit()
            finally:
                conn.close()

            store = loaders.DatasetStore(ds)
            req = store.load_requests(ds / "marketing_requests.csv")[0]

            # inspect_creative_media must survive EVERY corrupt/hostile file without crashing
            for aid in ("ad_zjpg", "ad_zmp4", "ad_cpng", "ad_cmp4", "ad_ext", "ad_huge", "ad_trav"):
                with self.subTest(ad_id=aid):
                    res = media.inspect_creative_media(store, req, aid, include_images=True, vision_cache_path=tmp_path / "none.json")
                    self.assertIn("text", res)
                    if aid == "ad_trav":
                        self.assertIn("Rejected media path", res["text"])
                        self.assertEqual(res["images"], [])
                    elif aid in ("ad_zjpg", "ad_zmp4", "ad_cpng", "ad_cmp4"):
                        self.assertIn("could not be decoded", res["text"])
                    else:
                        self.assertEqual(len(res["images"]), 1)

            # _collect_media_tasks skips traversal
            tasks = creative_vision._collect_media_tasks(store)
            rel_paths = [t["media_path"] for t in tasks]
            self.assertNotIn("../evil.jpg", rel_paths)

            # 4 concurrent duplicate-byte videos get 4 unique contact sheet paths
            dup_tasks = [t for t in tasks if t["media_path"].startswith("media/dup_")]
            self.assertEqual(len(dup_tasks), 4)
            seen_sheets: list[Path] = []
            sheet_lock = threading.Lock()

            def fake_sheet(vp: Path, ts: list[int], out_p: Path):
                with sheet_lock:
                    seen_sheets.append(out_p)
                out_p.write_bytes(b"jpg")
                return [{"index": 1, "timestamp_ms": 0, "timestamp": "00:00"}]

            def fake_vlm(*a, **kw):
                return (
                    {"visual_summary": "ok", "on_screen_text": "", "text_language": "none", "key_visual_elements": [], "scenes": []},
                    {"input_tokens": 1, "cached_input_tokens": 0, "output_tokens": 1},
                )

            with (
                mock.patch.object(creative_vision, "_video_duration_and_size", return_value=(5.0, (320, 240))),
                mock.patch.object(creative_vision, "_make_contact_sheet", side_effect=fake_sheet),
                mock.patch.object(creative_vision, "_run_codex_vision", side_effect=fake_vlm),
            ):
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    list(
                        ex.map(
                            lambda t: creative_vision.inspect_single_media(t, tmp_path / "i.json", tmp_path / "v.json", tmp_path, tmp_path),
                            dup_tasks,
                        )
                    )
            self.assertEqual(len(set(seen_sheets)), 4)

    def test_05_windows_reserved_device_names_and_edge_case_ids(self) -> None:
        hostile_ids = [
            "CON",
            "NUL",
            "PRN",
            "AUX",
            "COM1",
            "LPT1",
            "con.txt",
            "nul",
            "case_1.",
            "case_1 ",
            "case\x00_1",
            "case\n_1",
            "case\r_1",
            "case_" + "a" * 295,  # 300 chars
        ]
        with tempfile.TemporaryDirectory(prefix="chaos-winids-") as tmp:
            base = Path(tmp)
            accepted_by_main: list[str] = []
            accepted_by_ir: list[str] = []
            for cid in hostile_ids:
                try:
                    p = cli_main._safe_case_path(base, cid)
                    accepted_by_main.append(f"{cid!r} -> {p.name!r}")
                except ValueError:
                    pass
                p2 = independent_review.safe_trace_path(base, cid)
                if p2 is not None:
                    accepted_by_ir.append(f"{cid!r} -> {p2.name!r}")

            self.assertEqual(
                accepted_by_main,
                [],
                "main._safe_case_path accepted hostile Windows/control/oversized case_ids:\n"
                + "\n".join(accepted_by_main),
            )
            self.assertEqual(
                accepted_by_ir,
                [],
                "independent_review.safe_trace_path accepted hostile Windows/control/oversized case_ids:\n"
                + "\n".join(accepted_by_ir),
            )


# ===========================================================================
# Domain 3: Chaos-Monkey LLM / Network / Retry / Resume Storm
# ===========================================================================


class TestDomain3LlmNetworkAndResumeStorm(unittest.TestCase):
    def test_06_anthropic_tool_loop_chaos_monkey(self) -> None:
        # Subtest A: HTTP retry & transport bursts + secret redaction
        secret_key = "sk-ant-SUPER-SECRET-999"
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": secret_key}, clear=False):
            client = agent_mod.AnthropicMessagesClient(model="claude-test", base_url="https://mock.local")
        try:
            def _resp(status: int, body: dict[str, Any] | str, headers: dict[str, str] | None = None) -> httpx.Response:
                req = httpx.Request("POST", client.endpoint)
                if isinstance(body, dict):
                    return httpx.Response(status, json=body, headers=headers, request=req)
                return httpx.Response(status, text=body, headers=headers, request=req)

            # 429 -> 500 -> 502 -> 200 OK
            seq_ok = [
                _resp(429, "rate limited", {"retry-after": "0.5"}),
                _resp(500, "internal error"),
                _resp(502, "bad gateway"),
                _resp(200, {"content": [{"type": "text", "text": "{}"}], "usage": {"input_tokens": 5, "output_tokens": 5}}),
            ]
            with (
                mock.patch.object(client.http, "post", side_effect=seq_ok),
                mock.patch.object(agent_mod.time, "sleep", return_value=None),
            ):
                data = client.create(system="s", messages=[], tools=[])
                self.assertEqual(data["content"][0]["text"], "{}")

            # 503 -> 504 -> Timeout -> ConnectError -> raises redacted RuntimeError
            seq_fail = [
                _resp(503, f"unavailable {secret_key}"),
                _resp(504, "timeout"),
                httpx.TimeoutException(f"timed out with {secret_key}"),
                httpx.ConnectError(f"conn failed {secret_key}"),
            ]
            with (
                mock.patch.object(client.http, "post", side_effect=seq_fail),
                mock.patch.object(agent_mod.time, "sleep", return_value=None),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    client.create(system="s", messages=[], tools=[])
                self.assertNotIn(secret_key, str(ctx.exception))
        finally:
            client.close()

        # Subtest B: Malformed Anthropic responses in _call_until_final
        with tempfile.TemporaryDirectory(prefix="chaos-anth-malformed-") as tmp:
            ds = _build_bulk_dataset(
                Path(tmp), num_cases=1, scopes_per_case=1, deliveries_per_scope=1, num_ad_limits=0, num_ab_tests=0
            )
            store = loaders.DatasetStore(ds)
            req = store.load_requests(ds / "marketing_requests.csv")[0]

            malformed_cases: list[tuple[str, list[dict[str, Any]]]] = [
                (
                    "non_dict_content_items",
                    [{"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 5}, "content": ["oops", 123, None]}],
                ),
                (
                    "tool_use_missing_id",
                    [
                        {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 5}, "content": [{"type": "tool_use", "name": "query_ab_tests", "input": {}}]},
                        {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 5}, "content": [{"type": "text", "text": "{}"}]},
                    ],
                ),
                (
                    "tool_use_non_dict_input_str",
                    [
                        {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 5}, "content": [{"type": "tool_use", "id": "tu_1", "name": "get_campaign_brief", "input": "not-a-dict"}]},
                        {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 5}, "content": [{"type": "text", "text": "{}"}]},
                    ],
                ),
                (
                    "tool_use_non_dict_input_list",
                    [
                        {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 5}, "content": [{"type": "tool_use", "id": "tu_2", "name": "validate_allocation", "input": [1, 2, 3]}]},
                        {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 5}, "content": [{"type": "text", "text": "{}"}]},
                    ],
                ),
                (
                    "usage_null_tokens",
                    [{"model": "claude-test", "usage": {"input_tokens": None, "output_tokens": 5}, "content": [{"type": "text", "text": "{}"}]}],
                ),
                (
                    "usage_bool_tokens",
                    [{"model": "claude-test", "usage": {"input_tokens": True, "output_tokens": False}, "content": [{"type": "text", "text": "{}"}]}],
                ),
                (
                    "usage_negative_tokens",
                    [{"model": "claude-test", "usage": {"input_tokens": -5, "output_tokens": 5}, "content": [{"type": "text", "text": "{}"}]}],
                ),
                (
                    "unknown_tool_name",
                    [
                        {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 5}, "content": [{"type": "tool_use", "id": "tu_u", "name": "drop_table", "input": {}}]},
                        {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 5}, "content": [{"type": "text", "text": "{}"}]},
                    ],
                ),
            ]

            crashes: list[str] = []
            for label, resps in malformed_cases:
                class _SeqClient(_FastMockAnthropicClient):
                    def __init__(self, rlist: list[dict[str, Any]]) -> None:
                        super().__init__()
                        self._rlist = list(rlist)

                    def create(self, **kw: Any) -> dict[str, Any]:
                        return self._rlist.pop(0)

                ag = agent_mod.CampaignAgent(store, client=_SeqClient(resps))
                tools = agent_mod.CaseTools(store, req)
                try:
                    ag._call_until_final(
                        req,
                        tools,
                        [{"role": "user", "content": "go"}],
                        [],
                        set(),
                        {"calls": 0, "input_tokens": 0, "output_tokens": 0},
                    )
                    if label in ("usage_negative_tokens", "usage_bool_tokens", "usage_null_tokens"):
                        crashes.append(f"{label}: silently accepted invalid usage without raising RuntimeError!")
                except RuntimeError:
                    # Clean domain RuntimeError is acceptable for invalid usage/malformed provider payload
                    pass
                except Exception as exc:
                    crashes.append(f"{label}: unhandled {type(exc).__name__}: {exc}")

            # Infinite tool loop hits MAX_TOOL_ROUNDS cleanly with RuntimeError
            class _InfToolClient(_FastMockAnthropicClient):
                def create(self, **kw: Any) -> dict[str, Any]:
                    return {
                        "model": self.model,
                        "usage": {"input_tokens": 5, "output_tokens": 5},
                        "content": [{"type": "tool_use", "id": "t1", "name": "query_ab_tests", "input": {}}],
                    }

            ag_inf = agent_mod.CampaignAgent(store, client=_InfToolClient())
            with self.assertRaises(RuntimeError) as inf_ctx:
                ag_inf._call_until_final(
                    req, agent_mod.CaseTools(store, req), [{"role": "user", "content": "go"}], [], set(), {"calls": 0, "input_tokens": 0, "output_tokens": 0}
                )
            self.assertIn("exceeded", str(inf_ctx.exception))

            # Subtest C: Mid-run model name change under 16 threads
            ds16 = _build_bulk_dataset(
                Path(tmp) / "ds16", num_cases=16, scopes_per_case=1, deliveries_per_scope=1, num_ad_limits=0, num_ab_tests=0
            )
            store16 = loaders.DatasetStore(ds16)
            reqs16 = store16.load_requests(ds16 / "marketing_requests.csv")
            ag_flip = agent_mod.CampaignAgent(store16, client=_FastMockAnthropicClient(flip_model_on_call=10))
            flip_errors: list[Exception] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                futs = [ex.submit(ag_flip.run_case, r) for r in reqs16]
                for f in futs:
                    try:
                        f.result()
                    except Exception as exc:
                        flip_errors.append(exc)
            self.assertTrue(
                any(isinstance(e, RuntimeError) and "model route changed" in str(e) for e in flip_errors),
                f"Expected model route change RuntimeError, got: {flip_errors}",
            )

            self.assertEqual(crashes, [], "Anthropic chaos crashes/acceptances:\n" + "\n".join(crashes))

    def test_07_codex_dossier_chaos_monkey(self) -> None:
        secret_key = "sk-openai-CHAOS-SECRET-777"
        with (
            mock.patch.object(agent_mod.shutil, "which", return_value="codex"),
            mock.patch.object(agent_mod.time, "sleep", return_value=None),
            mock.patch.dict(os.environ, {"OPENAI_API_KEY": secret_key}, clear=False),
        ):
            client = agent_mod.CodexExecClient(model="gpt-chaos")
            try:
                crashes: list[str] = []

                # 1. 0 turn.completed events
                p_zero = subprocess.CompletedProcess(
                    ["codex"], 0, stdout=json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": '{"ok":1}'}}), stderr=""
                )
                with mock.patch.object(agent_mod.subprocess, "run", return_value=p_zero):
                    txt, usage = client.generate_plan_json(system="s", user_prompt="u")
                    self.assertEqual(txt, '{"ok":1}')
                    self.assertEqual(usage["input_tokens"], 0)

                # 2. 5 turn.completed events with null token fields!
                null_turns = "\n".join(
                    [
                        json.dumps({"type": "turn.completed", "usage": {"input_tokens": None, "cached_input_tokens": None, "output_tokens": None}}),
                        json.dumps({"type": "turn.completed", "usage": None}),
                        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 50, "cached_input_tokens": None, "output_tokens": 10}}),
                        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 20, "output_tokens": 5}}),
                        json.dumps({"type": "turn.completed", "usage": {"input_tokens": "bad", "output_tokens": 5}}),
                        "NON-JSON NOISE {broken",
                        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": '{"ok":2}'}}),
                    ]
                )
                p_nulls = subprocess.CompletedProcess(["codex"], 0, stdout=null_turns, stderr="")
                try:
                    with mock.patch.object(agent_mod.subprocess, "run", return_value=p_nulls):
                        client.generate_plan_json(system="s", user_prompt="u")
                except Exception as exc:
                    crashes.append(f"turn.completed with null/bad usage crashed: {type(exc).__name__}: {exc}")

                # 3. Secret redaction in stderr on rc=1 burst
                p_err = subprocess.CompletedProcess(["codex"], 1, stdout="", stderr=f"fatal error leaked {secret_key}")
                with mock.patch.object(agent_mod.subprocess, "run", return_value=p_err):
                    with self.assertRaises(RuntimeError) as err_ctx:
                        client.generate_plan_json(system="s", user_prompt="u")
                    self.assertNotIn(secret_key, str(err_ctx.exception))

                # 4. rc=1 burst (2 fails then success)
                p_ok = subprocess.CompletedProcess(
                    ["codex"], 0, stdout="noise\n" + json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": '{"ok":3}'}}), stderr=""
                )
                with mock.patch.object(agent_mod.subprocess, "run", side_effect=[p_err, p_err, p_ok]):
                    txt, _ = client.generate_plan_json(system="s", user_prompt="u")
                    self.assertEqual(txt, '{"ok":3}')

                # 5. Empty stdout -> RuntimeError
                p_empty = subprocess.CompletedProcess(["codex"], 0, stdout="", stderr="")
                with mock.patch.object(agent_mod.subprocess, "run", return_value=p_empty):
                    with self.assertRaises(RuntimeError):
                        client.generate_plan_json(system="s", user_prompt="u")

                # 6. TimeoutExpired burst -> RuntimeError
                with mock.patch.object(agent_mod.subprocess, "run", side_effect=subprocess.TimeoutExpired(["codex"], 1)):
                    with self.assertRaises(RuntimeError):
                        client.generate_plan_json(system="s", user_prompt="u")

                # 7. Giant Unicode / emoji / RTL / Hindi / Telugu / CRLF / quotes rationale CSV round-trip
                with tempfile.TemporaryDirectory(prefix="chaos-unicode-") as tmp:
                    out_csv = Path(tmp) / "unicode.csv"
                    wild_text = (
                        'Quotes "inside", commas, \r\n newlines\r\n'
                        "Emoji: 🚀🔥🎯 | RTL: مرحبا بالعالم | Hindi: नमस्ते दुनिया | Telugu: నమస్కారం ప్రపంచం\n"
                    ) * 50
                    row = {
                        "case_id": "case_u1",
                        "allocations_json": [],
                        "unallocated_budget_usd": 100.0,
                        "decision_metrics_json": [],
                        "creative_recommendations_json": [],
                        "comparisons_json": [],
                        "evidence_refs_json": [],
                        "rationale": wild_text,
                    }
                    cli_main.write_output(out_csv, [row])
                    with out_csv.open(encoding="utf-8", newline="") as fh:
                        read_back = list(csv.DictReader(fh))[0]
                    self.assertEqual(read_back["rationale"], wild_text.replace("\r\n", "\n").replace("\r", "\n"))

                self.assertEqual(crashes, [], "Codex chaos crashes:\n" + "\n".join(crashes))
            finally:
                client.close()

    def test_08_crash_and_resume_chaos_storm(self) -> None:
        with tempfile.TemporaryDirectory(prefix="chaos-resume-storm-") as tmp:
            tmp_path = Path(tmp)
            ds = _build_bulk_dataset(
                tmp_path / "ds", num_cases=100, scopes_per_case=1, deliveries_per_scope=1, num_ad_limits=0, num_ab_tests=0
            )
            out_csv = tmp_path / "output.csv"
            trace_dir = tmp_path / "traces"
            ckpt_dir = tmp_path / "traces-rows"
            usage_md = tmp_path / "usage.md"

            rng = random.Random(2026)
            all_ids = [f"case_{i:04d}" for i in range(1, 101)]
            fail_ids = set(rng.sample(all_ids, 30))

            # Pass 1: 30% fail randomly
            args1 = argparse.Namespace(
                requests=ds / "marketing_requests.csv",
                dataset=ds,
                output=out_csv,
                traces=trace_dir,
                usage_report=usage_md,
                backend="codex",
                model="gpt-chaos-fast",
                base_url=None,
                reasoning_effort="low",
                workers=8,
                resume=False,
                vision_cache=tmp_path / "vc.json",
                input_price_per_million=None,
                output_price_per_million=None,
                max_requests=0,
            )
            with (
                mock.patch.object(cli_main, "_select_client", return_value=_FastMockCodexClient(fail_case_ids=fail_ids)),
                mock.patch.object(cli_main, "build_vision_cache", return_value={"assets": {}, "usage": {}}),
            ):
                with self.assertRaises(RuntimeError):
                    cli_main.run(args1)

            saved_ids = sorted(p.stem for p in ckpt_dir.glob("*.json"))
            self.assertEqual(len(saved_ids), 70)

            # Sabotage 15 saved checkpoints/traces with every corruption mode!
            sabotage_targets = saved_ids[:15]
            sabotage_modes = [
                "zero_byte",
                "truncated_json",
                "json_list",
                "json_null",
                "json_int",
                "invalid_utf8",
                "missing_usage",
                "bool_calls",
                "mismatch_case_id",
                "mismatch_as_of",
                "stale_prompt_hash",
                "fallback_true",
                "zero_calls",
                "negative_tokens",
                "missing_header_key",
            ]
            for cid, mode in zip(sabotage_targets, sabotage_modes):
                rpath = ckpt_dir / f"{cid}.json"
                tpath = trace_dir / f"{cid}.json"
                if mode == "zero_byte":
                    rpath.write_bytes(b"")
                elif mode == "truncated_json":
                    tpath.write_text('{"trace_version": 1, "case_id":', encoding="utf-8")
                elif mode == "json_list":
                    rpath.write_text("[]", encoding="utf-8")
                elif mode == "json_null":
                    tpath.write_text("null", encoding="utf-8")
                elif mode == "json_int":
                    rpath.write_text("123", encoding="utf-8")
                elif mode == "invalid_utf8":
                    tpath.write_bytes(b"\xff\xfe\x00\x80")
                elif mode == "missing_usage":
                    t = json.loads(tpath.read_text(encoding="utf-8"))
                    t["model"].pop("usage", None)
                    tpath.write_text(json.dumps(t), encoding="utf-8")
                elif mode == "bool_calls":
                    t = json.loads(tpath.read_text(encoding="utf-8"))
                    t["model"]["usage"]["calls"] = True
                    tpath.write_text(json.dumps(t), encoding="utf-8")
                elif mode == "mismatch_case_id":
                    t = json.loads(tpath.read_text(encoding="utf-8"))
                    t["case_id"] = "case_9999"
                    tpath.write_text(json.dumps(t), encoding="utf-8")
                elif mode == "mismatch_as_of":
                    t = json.loads(tpath.read_text(encoding="utf-8"))
                    t["as_of"] = "2020-01-01"
                    tpath.write_text(json.dumps(t), encoding="utf-8")
                elif mode == "stale_prompt_hash":
                    t = json.loads(tpath.read_text(encoding="utf-8"))
                    t["model"]["prompt_hash"] = "STALE_HASH"
                    tpath.write_text(json.dumps(t), encoding="utf-8")
                elif mode == "fallback_true":
                    t = json.loads(tpath.read_text(encoding="utf-8"))
                    t["allocation_validation"]["fallback"] = True
                    tpath.write_text(json.dumps(t), encoding="utf-8")
                elif mode == "zero_calls":
                    t = json.loads(tpath.read_text(encoding="utf-8"))
                    t["model"]["usage"]["calls"] = 0
                    tpath.write_text(json.dumps(t), encoding="utf-8")
                elif mode == "negative_tokens":
                    t = json.loads(tpath.read_text(encoding="utf-8"))
                    t["model"]["usage"]["input_tokens"] = -1
                    tpath.write_text(json.dumps(t), encoding="utf-8")
                elif mode == "missing_header_key":
                    r = json.loads(rpath.read_text(encoding="utf-8"))
                    r.pop("rationale", None)
                    rpath.write_text(json.dumps(r), encoding="utf-8")

            # Pass 2: Resume with 16 workers and zero injected failures -> 100/100 must recover!
            args2 = argparse.Namespace(**vars(args1))
            args2.resume = True
            args2.workers = 16
            with (
                mock.patch.object(cli_main, "_select_client", return_value=_FastMockCodexClient()),
                mock.patch.object(cli_main, "build_vision_cache", return_value={"assets": {}, "usage": {}}),
            ):
                rc2 = cli_main.run(args2)
            self.assertEqual(rc2, 0)

            report, _ = eval_main.make_report(
                ds / "marketing_requests.csv",
                out_csv,
                trace_dir,
                tmp_path / "eval.md",
                None,
                tmp_path / "scratch",
                dataset_dir=ds,
            )
            self.assertEqual(report["summary"]["requested_cases"], 100)
            self.assertEqual(report["summary"]["fail"], 0, report["summary"])


# ===========================================================================
# Domain 4: Financial Precision & Cutoff Edge-Case Chaos
# ===========================================================================


class TestDomain4FinancialPrecisionAndCutoffChaos(unittest.TestCase):
    def test_09_penny_drift_and_extreme_budget_chaos(self) -> None:
        with tempfile.TemporaryDirectory(prefix="chaos-fin-") as tmp:
            tmp_path = Path(tmp)
            # Build dataset with 500 pooled deliveries, extreme ratio 8000001/100000000, den=0, cutoff traps
            deliveries_500 = [
                (f"d500_{i:03d}", "scope_500", "2026-01-10", 100, 5, 0, 0, 0.01, "ad_1")
                for i in range(500)
            ]
            outcomes_500 = [
                (f"o500_{i:03d}", f"d500_{i:03d}", "purchase", "outcome", 1, "2026-01-12", None, "ok")
                for i in range(500)
            ]
            sec_500 = [
                (f"s500_{i:03d}", f"d500_{i:03d}", "refund_rate_pct", 1, 100, 7, "2026-01-12", None)
                for i in range(500)
            ]

            ds = _build_bulk_dataset(
                tmp_path / "ds", num_cases=1, scopes_per_case=1, deliveries_per_scope=1, num_ad_limits=0, num_ab_tests=0
            )
            # Add extra scopes, deliveries, outcomes, secondary, and ad_limits directly
            def _exec(db: str, sql: str, rows: list[tuple[Any, ...]]) -> None:
                c = sqlite3.connect(str(ds / db))
                try:
                    c.executemany(sql, rows)
                    c.commit()
                finally:
                    c.close()

            _exec(
                "case_scopes.sqlite",
                "INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    ("scope_500", "case_0001", "US", "N", "all", "Meta", "Feed", "m", "iOS", "en", "25-34", 1, 999999999.99),
                    ("scope_edge", "case_0001", "US", "N", "all", "Meta", "Feed", "m", "iOS", "en", "25-34", 1, 1000.0),
                ],
            )
            _exec(
                "ads.sqlite",
                "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
                [
                    ("ad_8000001", "campaign_1", "c", "cta", "", "campaign", "B"),
                    ("ad_den0", "campaign_1", "c", "cta", "", "campaign", "B"),
                    ("ad_past_settle", "campaign_1", "c", "cta", "", "campaign", "B"),
                    ("ad_lim_trap1", "campaign_1", "c", "cta", "", "campaign", "B"),
                    ("ad_lim_trap2", "campaign_1", "c", "cta", "", "campaign", "B"),
                ],
            )
            _exec(
                "delivery_report.sqlite",
                "INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)",
                deliveries_500
                + [
                    ("d_8000001", "scope_edge", "2026-01-10", 100000000, 1000, 0, 0, 100.0, "ad_8000001"),
                    ("d_den0", "scope_edge", "2026-01-10", 1000, 10, 0, 0, -5.0, "ad_den0"),
                    ("d_ps", "scope_edge", "2026-01-10", 1000, 10, 0, 0, 50.0, "ad_past_settle"),
                    ("d_lt1", "scope_edge", "2026-01-10", 1000, 10, 0, 0, 50.0, "ad_lim_trap1"),
                    ("d_lt2", "scope_edge", "2026-01-10", 1000, 10, 0, 0, 50.0, "ad_lim_trap2"),
                ],
            )
            _exec(
                "outcome_reports.sqlite",
                "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
                outcomes_500
                + [
                    ("o_8000001", "d_8000001", "purchase", "outcome", 10, "2026-01-12", None, "ok"),
                    ("o_den0", "d_den0", "purchase", "outcome", 5, "2026-01-12", None, "ok"),
                    # settles_on <= as_of with count=None -> NOT pending!
                    ("o_ps", "d_ps", "purchase", "outcome", None, "2026-01-11", "2026-01-14", "expired_pending"),
                ],
            )
            _exec(
                "secondary_reports.sqlite",
                "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
                sec_500
                + [
                    ("s_8000001", "d_8000001", "refund_rate_pct", 8000001, 100000000, 7, "2026-01-12", None),
                    ("s_den0", "d_den0", "refund_rate_pct", 0, 0, 7, "2026-01-12", None),
                ],
            )
            _exec(
                "ad_limits.sqlite",
                "INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)",
                [
                    # effective_on <= as_of < reported_on -> NOT effective!
                    ("lim_t1", "scope_edge", "ad_lim_trap1", 0.0, 0, "2026-01-10", "2026-01-20", "future report"),
                    # reported_on <= as_of < effective_on -> NOT effective!
                    ("lim_t2", "scope_edge", "ad_lim_trap2", 0.0, 0, "2026-01-20", "2026-01-10", "future effective"),
                ],
            )

            store = loaders.DatasetStore(ds)
            as_of = date(2026, 1, 15)

            # 1. 500 pooled deliveries exact Decimal spend = $5.00, 500 outcomes -> CPO $0.01
            req_base = store.load_requests(ds / "marketing_requests.csv")[0]
            pm_500 = evidence.compute_pair_metrics(
                store, req_base, store.scopes_by_id["scope_500"], "ad_1", store.deliveries_by_pair[("scope_500", "ad_1")]
            )
            self.assertEqual(pm_500["spend_usd"], 5.0)
            self.assertEqual(pm_500["qualifying_outcomes"], 500)
            self.assertEqual(pm_500["primary"]["value"], 0.01)

            # 2. 8000001 / 100000000 = 8.000001% vs <= 8% MUST FAIL!
            pm_8m = evidence.compute_pair_metrics(
                store, req_base, store.scopes_by_id["scope_edge"], "ad_8000001", store.deliveries_by_pair[("scope_edge", "ad_8000001")]
            )
            self.assertEqual(pm_8m["secondary"]["value"], 8.0)
            self.assertIs(pm_8m["secondary"]["meets_limit"], False)

            # 3. denominator = 0 -> no ZeroDivisionError, unavailable
            pm_d0 = evidence.compute_pair_metrics(
                store, req_base, store.scopes_by_id["scope_edge"], "ad_den0", store.deliveries_by_pair[("scope_edge", "ad_den0")]
            )
            self.assertEqual(pm_d0["secondary"]["status"], "unavailable")
            self.assertIsNone(pm_d0["secondary"]["value"])

            # 4. settles_on <= as_of with count=None -> unavailable (NOT pending)
            pm_ps = evidence.compute_pair_metrics(
                store, req_base, store.scopes_by_id["scope_edge"], "ad_past_settle", store.deliveries_by_pair[("scope_edge", "ad_past_settle")]
            )
            self.assertEqual(pm_ps["primary"]["status"], "unavailable")

            # 5. Ad limit cutoff traps
            self.assertIsNone(evidence.get_effective_ad_limit(store, "scope_edge", "ad_lim_trap1", as_of))
            self.assertIsNone(evidence.get_effective_ad_limit(store, "scope_edge", "ad_lim_trap2", as_of))

            # 6. Extreme budgets ($0.00, $0.01, $999999999.99), 50 x $0.01 placements, 0.005/0.004 rounding
            req_0 = schemas.RequestRecord(**{**req_base.__dict__, "budget_usd": Decimal("0.00")})
            req_01 = schemas.RequestRecord(**{**req_base.__dict__, "budget_usd": Decimal("0.01")})
            req_huge = schemas.RequestRecord(**{**req_base.__dict__, "budget_usd": Decimal("999999999.99")})
            req_50c = schemas.RequestRecord(**{**req_base.__dict__, "budget_usd": Decimal("0.50")})

            self.assertTrue(agent_mod.CaseTools(store, req_0).validate_allocations([])["passed"])
            self.assertFalse(
                agent_mod.CaseTools(store, req_0).validate_allocations(
                    [{"ad_variant_id": "ad_1", "scope_id": "scope_500", "allocation_usd": 0.01}]
                )["passed"]
            )
            self.assertTrue(
                agent_mod.CaseTools(store, req_01).validate_allocations(
                    [{"ad_variant_id": "ad_1", "scope_id": "scope_500", "allocation_usd": 0.01}]
                )["passed"]
            )
            res_huge = agent_mod.CaseTools(store, req_huge).validate_allocations(
                [{"ad_variant_id": "ad_1", "scope_id": "scope_500", "allocation_usd": 999999999.99}]
            )
            self.assertTrue(res_huge["passed"], res_huge["errors"])
            self.assertEqual(res_huge["unallocated_budget_usd"], 0.0)

            res_50 = agent_mod.CaseTools(store, req_50c).validate_allocations(
                [{"ad_variant_id": "ad_1", "scope_id": "scope_500", "allocation_usd": 0.01} for _ in range(50)]
            )
            self.assertTrue(res_50["passed"], res_50["errors"])
            self.assertEqual(res_50["allocation_total_usd"], 0.5)
            self.assertEqual(res_50["unallocated_budget_usd"], 0.0)

            # 0.004 rounds to 0.00 (rejected <= 0); 0.005 rounds half up to 0.01 (accepted)
            self.assertFalse(
                agent_mod.CaseTools(store, req_01).validate_allocations(
                    [{"ad_variant_id": "ad_1", "scope_id": "scope_500", "allocation_usd": 0.004}]
                )["passed"]
            )
            self.assertTrue(
                agent_mod.CaseTools(store, req_01).validate_allocations(
                    [{"ad_variant_id": "ad_1", "scope_id": "scope_500", "allocation_usd": 0.005}]
                )["passed"]
            )

            # 7. Boolean allocation_usd = True MUST be rejected by BOTH validate_allocations AND schemas.AgentPlanOutput!
            bool_bugs: list[str] = []
            res_bool_alloc = agent_mod.CaseTools(store, req_base).validate_allocations(
                [{"ad_variant_id": "ad_1", "scope_id": "scope_500", "allocation_usd": True}]
            )
            if res_bool_alloc["passed"]:
                bool_bugs.append("CaseTools.validate_allocations ACCEPTED allocation_usd=True (bool)!")

            try:
                schemas.AgentPlanOutput.model_validate(
                    {
                        "allocations_json": [
                            {"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_500"}, "allocation_usd": True}
                        ],
                        "unallocated_budget_usd": False,
                        "decision_metrics_json": [],
                        "creative_recommendations_json": [],
                        "comparisons_json": [],
                        "evidence_refs_json": [],
                        "rationale": "bool test",
                    }
                )
                bool_bugs.append("schemas.AgentPlanOutput ACCEPTED boolean True/False for allocation_usd / unallocated_budget_usd!")
            except ValidationError:
                pass

            self.assertEqual(bool_bugs, [], "Boolean numeric coercion bugs:\n" + "\n".join(bool_bugs))


# ===========================================================================
# Domain 5: Adversarial Fuzzing of Evaluators & Packager
# ===========================================================================


class TestDomain5AdversarialEvaluatorFuzzMatrix(unittest.TestCase):
    def test_10_hostile_evaluator_fuzz_matrix(self) -> None:
        with tempfile.TemporaryDirectory(prefix="chaos-fuzz-") as tmp:
            tmp_path = Path(tmp)
            ds = _build_bulk_dataset(
                tmp_path / "ds", num_cases=1, scopes_per_case=1, deliveries_per_scope=1, num_ad_limits=0, num_ab_tests=0
            )
            ir_data = independent_review.Data(dataset_dir=ds, requests_path=ds / "marketing_requests.csv")
            lookup = independent_review.iter_source_lookup(ir_data)
            checker = independent_review.CaseChecker(ir_data, lookup)
            req = ir_data.requests["case_0001"]

            crashes: list[str] = []
            missed_fails: list[str] = []

            def _fuzz_ir_row(label: str, row_mut: dict[str, Any], expect_fail: bool = True) -> None:
                row = _make_base_row()
                row.update(row_mut)
                try:
                    issues = checker.check(req, row)
                    if expect_fail and not any(i.get("level") == "FAIL" for i in issues):
                        missed_fails.append(f"IR[{label}]: produced 0 FAILs (issues={issues})")
                except Exception as exc:
                    crashes.append(f"IR[{label}]: CRASH {type(exc).__name__}: {exc}")

            def _fuzz_trace(label: str, row_mut: dict[str, Any], trace_mut: Any, expect_fail: bool = True) -> None:
                row = _make_base_row()
                row.update(row_mut)
                tr = trace_mut if not isinstance(trace_mut, dict) else trace_mut
                issues: list[tuple[str, str, str]] = []
                try:
                    trace_audit.audit_case("case_0001", req, row, tr, issues)
                    if expect_fail and not any(lvl == "FAIL" for lvl, _, _ in issues):
                        missed_fails.append(f"TA[{label}]: produced 0 FAILs (issues={issues})")
                except Exception as exc:
                    crashes.append(f"TA[{label}]: CRASH {type(exc).__name__}: {exc}")

            # --- A. Booleans in numeric fields (IR + TA) ---
            _fuzz_ir_row(
                "bool_allocation_usd_true",
                {
                    "allocations_json": json.dumps([{"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_0001_1"}, "allocation_usd": True}]),
                    "unallocated_budget_usd": "199.0",
                },
            )
            _fuzz_ir_row(
                "bool_unallocated_true",
                {"allocations_json": "[]", "unallocated_budget_usd": "True"},
            )
            _fuzz_ir_row(
                "bool_primary_value",
                {
                    "decision_metrics_json": json.dumps([
                        {
                            "ad_variant_id": "ad_1",
                            "scope": {"scope_id": "scope_0001_1"},
                            "primary": {"name": "cost_per_outcome", "value": True, "unit": "USD", "status": "confirmed"},
                            "secondary": {"name": "refund_rate_pct", "value": 4.0, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 8.0, "meets_limit": True},
                        }
                    ])
                },
            )
            _fuzz_ir_row(
                "bool_secondary_value",
                {
                    "decision_metrics_json": json.dumps([
                        {
                            "ad_variant_id": "ad_1",
                            "scope": {"scope_id": "scope_0001_1"},
                            "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                            "secondary": {"name": "refund_rate_pct", "value": False, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 8.0, "meets_limit": True},
                        }
                    ])
                },
            )
            _fuzz_ir_row(
                "bool_secondary_limit",
                {
                    "decision_metrics_json": json.dumps([
                        {
                            "ad_variant_id": "ad_1",
                            "scope": {"scope_id": "scope_0001_1"},
                            "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                            "secondary": {"name": "refund_rate_pct", "value": 4.0, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": True, "meets_limit": True},
                        }
                    ])
                },
            )

            # --- B. Non-dict / non-list / None / int inside EVERY JSON column & nested object (IR) ---
            for col in independent_review.JSON_COLS:
                for bad_json in ("null", "123", '"str"', "{}", "[1, 2]", "[null]", '["x"]', "[[1]]"):
                    _fuzz_ir_row(f"bad_{col}_{bad_json}", {col: bad_json})

            _fuzz_ir_row(
                "alloc_scope_is_int",
                {"allocations_json": json.dumps([{"ad_variant_id": "ad_1", "scope": 123, "allocation_usd": 200.0}])},
            )
            _fuzz_ir_row(
                "alloc_ad_id_is_list",
                {"allocations_json": json.dumps([{"ad_variant_id": ["ad_1"], "scope": {"scope_id": "scope_0001_1"}, "allocation_usd": 200.0}])},
            )
            _fuzz_ir_row(
                "alloc_scope_id_is_list",
                {"allocations_json": json.dumps([{"ad_variant_id": "ad_1", "scope": {"scope_id": ["scope_0001_1"]}, "allocation_usd": 200.0}])},
            )
            _fuzz_ir_row(
                "dm_primary_is_list",
                {"decision_metrics_json": json.dumps([{"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_0001_1"}, "primary": [1, 2], "secondary": [3, 4]}])},
            )
            _fuzz_ir_row(
                "dm_scope_is_string",
                {"decision_metrics_json": json.dumps([{"ad_variant_id": "ad_1", "scope": "scope_0001_1", "primary": {}, "secondary": {}}])},
            )
            _fuzz_ir_row(
                "dm_ad_id_is_dict",
                {"decision_metrics_json": json.dumps([{"ad_variant_id": {"x": 1}, "scope": {"scope_id": "scope_0001_1"}, "primary": {}, "secondary": {}}])},
            )
            _fuzz_ir_row(
                "dm_invalid_primary_name_and_status",
                {
                    "decision_metrics_json": json.dumps([
                        {
                            "ad_variant_id": "ad_1",
                            "scope": {"scope_id": "scope_0001_1"},
                            "primary": {"name": "bogus_metric", "value": 10.0, "unit": "USD", "status": "BOGUS_STATUS"},
                            "secondary": {"name": "refund_rate_pct", "value": 4.0, "unit": "bogus_unit", "status": "BOGUS_STATUS", "operator": "<=", "limit": 8.0, "meets_limit": True},
                        }
                    ])
                },
            )
            _fuzz_ir_row(
                "cmp_arms_non_strings",
                {"comparisons_json": json.dumps([{"status": "proposed", "comparison_id": None, "arms": [True, 123], "varied": [None, {}], "held_fixed": [1], "decision_rule": "pick"}])},
            )
            _fuzz_ir_row(
                "cmp_negative_cost",
                {"comparisons_json": json.dumps([{"status": "proposed", "comparison_id": None, "arms": ["a", "b"], "varied": ["x"], "held_fixed": ["y"], "decision_rule": "pick", "estimated_cost_usd": -100}])},
            )
            _fuzz_ir_row(
                "cmp_analyzed_null_id",
                {"comparisons_json": json.dumps([{"status": "analyzed", "comparison_id": None, "arms": ["a", "b"], "varied": [], "held_fixed": [], "finding": "x"}])},
            )
            _fuzz_ir_row(
                "cmp_finding_is_int",
                {"comparisons_json": json.dumps([{"status": "analyzed", "comparison_id": "cmp_1", "arms": ["a", "b"], "varied": [], "held_fixed": [], "finding": 123}])},
            )
            _fuzz_ir_row(
                "cmp_rule_is_int",
                {"comparisons_json": json.dumps([{"status": "proposed", "comparison_id": None, "arms": ["a", "b"], "varied": [], "held_fixed": [], "decision_rule": 123}])},
            )
            _fuzz_ir_row(
                "creative_element_is_int",
                {"creative_recommendations_json": json.dumps([{"ad_variant_id": "ad_1", "element": 123, "proposed_change": 456}])},
            )
            _fuzz_ir_row(
                "creative_ad_id_is_dict",
                {"creative_recommendations_json": json.dumps([{"ad_variant_id": {"x": 1}, "element": "cta", "proposed_change": "change"}])},
            )
            _fuzz_ir_row(
                "evidence_sid_is_list",
                {"evidence_refs_json": json.dumps([{"source_id": ["case_0001"], "detail": 123}])},
            )
            _fuzz_ir_row(
                "rationale_is_none",
                {"rationale": None},
            )

            # --- C. Hostile Trace Audit payloads ---
            for bad_root in (None, [], 123, "str"):
                _fuzz_trace(f"trace_root_{type(bad_root).__name__}", {}, bad_root)

            for field_name, bad_val in [
                ("model", None),
                ("model", []),
                ("tool_calls", "not-list"),
                ("retrieved_source_ids", "not-list"),
                ("retrieved_source_ids", [{"unhashable": 1}]),
                ("final", [1, 2]),
                ("metrics", "not-list"),
                ("allocation_validation", "not-dict"),
            ]:
                tr = _make_base_trace()
                tr[field_name] = bad_val
                _fuzz_trace(f"trace_field_{field_name}_{type(bad_val).__name__}", {}, tr)

            # Booleans in trace model/usage
            for u_field in ("calls", "input_tokens", "output_tokens"):
                tr = _make_base_trace()
                tr["model"]["usage"][u_field] = True
                _fuzz_trace(f"trace_bool_usage_{u_field}", {}, tr)

            tr_btemp = _make_base_trace()
            tr_btemp["model"]["temperature"] = True
            _fuzz_trace("trace_bool_temperature", {}, tr_btemp)

            # Unhashable / non-string ad_id / scope_id in trace & output
            tr_unhash = _make_base_trace()
            tr_unhash["tool_calls"][0]["source_ids"] = [{"bad": "dict"}]
            _fuzz_trace("trace_unhashable_tool_source_id", {}, tr_unhash)

            tr_unhash_alloc = _make_base_trace()
            tr_unhash_alloc["final"]["allocations"] = [{"ad_variant_id": ["a"], "scope_id": {"s": 1}, "allocation_usd": 10}]
            _fuzz_trace("trace_unhashable_final_alloc", {}, tr_unhash_alloc)

            _fuzz_trace(
                "output_unhashable_alloc_key",
                {"allocations_json": json.dumps([{"ad_variant_id": ["ad_1"], "scope": {"scope_id": ["s1"]}, "allocation_usd": 10}])},
                _make_base_trace(),
            )
            _fuzz_trace(
                "output_unhashable_dm_key",
                {"decision_metrics_json": json.dumps([{"ad_variant_id": {"a": 1}, "scope": {"scope_id": ["s1"]}, "primary": {"value": 1}, "secondary": {"value": 1}}])},
                _make_base_trace(),
            )
            _fuzz_trace(
                "output_unhashable_evidence_sid",
                {"evidence_refs_json": json.dumps([{"source_id": ["case_0001"], "detail": "x"}])},
                _make_base_trace(),
            )
            _fuzz_trace(
                "output_unhashable_creative_source",
                {"creative_recommendations_json": json.dumps([{"ad_variant_id": "ad_1", "element": "c", "proposed_change": "p", "source_id": ["x"]}])},
                _make_base_trace(),
            )

            # --- D. Hostile CSV & file-level bytes (invalid UTF-8, NUL bytes, unbalanced quotes, extra columns) ---
            file_chaos_cases = [
                ("invalid_utf8_csv", b"\xff\xfe\x00\x80invalid_utf8"),
                ("nul_bytes_csv", ("case_id,allocations_json\ncase_0001,\x00[]\n").encode("utf-8")),
                ("unbalanced_quotes_csv", b'case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale\ncase_0001,"unclosed,0,[],[],[],[],ok\n'),
                ("extra_columns_csv", b"case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale\ncase_0001,[],200,[],[],[],[],ok,EXTRA1,EXTRA2\n"),
            ]
            tr_dir_fuzz = tmp_path / "tr_fuzz"
            tr_dir_fuzz.mkdir()
            (tr_dir_fuzz / "case_0001.json").write_bytes(b"\xff\xfe\x80\x81")  # invalid UTF-8 trace

            for label, raw_bytes in file_chaos_cases:
                bad_csv = tmp_path / f"{label}.csv"
                bad_csv.write_bytes(raw_bytes)
                # independent_review.run
                try:
                    rc_ir = independent_review.run(
                        argparse.Namespace(
                            dataset=str(ds),
                            requests=str(ds / "marketing_requests.csv"),
                            output=str(bad_csv),
                            report=str(tmp_path / f"ir_{label}.json"),
                            traces=str(tr_dir_fuzz),
                        )
                    )
                    if rc_ir == 0:
                        missed_fails.append(f"IR_FILE[{label}]: returned exit code 0!")
                except Exception as exc:
                    crashes.append(f"IR_FILE[{label}]: CRASH {type(exc).__name__}: {exc}")

                # trace_audit.run
                try:
                    rc_ta = trace_audit.run(
                        argparse.Namespace(
                            requests=str(ds / "marketing_requests.csv"),
                            output=str(bad_csv),
                            traces=str(tr_dir_fuzz),
                            report=str(tmp_path / f"ta_{label}.json"),
                            skip_missing=False,
                        )
                    )
                    if rc_ta == 0:
                        missed_fails.append(f"TA_FILE[{label}]: returned exit code 0!")
                except Exception as exc:
                    crashes.append(f"TA_FILE[{label}]: CRASH {type(exc).__name__}: {exc}")

                # eval_main.make_report
                try:
                    eval_main.make_report(
                        ds / "marketing_requests.csv",
                        bad_csv,
                        tr_dir_fuzz,
                        tmp_path / f"eval_{label}.md",
                        None,
                        tmp_path / f"scratch_{label}",
                        dataset_dir=ds,
                    )
                except Exception as exc:
                    crashes.append(f"EVAL_MAIN_FILE[{label}]: CRASH {type(exc).__name__}: {exc}")

            summary_lines: list[str] = []
            if crashes:
                summary_lines.append(f"=== UNHANDLED CRASHES ({len(crashes)}) ===")
                summary_lines.extend(crashes)
            if missed_fails:
                summary_lines.append(f"=== MISSED FAILURES / BLIND SPOTS ({len(missed_fails)}) ===")
                summary_lines.extend(missed_fails)

            self.assertEqual(summary_lines, [], "\n".join(summary_lines))


if __name__ == "__main__":
    unittest.main()
