"""Comprehensive unittest suite covering loaders, schemas, evidence, media, agent, CLI, evaluation, and packaging."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import zipfile
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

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
import loaders
import main as cli_main
import media
import package_submission
import schemas
import independent_review
import trace_audit


def _load_eval_main():
    spec = importlib.util.spec_from_file_location("eval_main", EVAL_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eval_main = _load_eval_main()


# ---------------------------------------------------------------------------
# Helpers for isolated synthetic SQLite datasets & requests
# ---------------------------------------------------------------------------


def _create_synthetic_dataset(
    base_dir: Path,
    *,
    briefs: dict[str, str] | None = None,
    scopes: list[tuple[Any, ...]] | None = None,
    ads: list[tuple[Any, ...]] | None = None,
    deliveries: list[tuple[Any, ...]] | None = None,
    outcomes: list[tuple[Any, ...]] | None = None,
    secondary: list[tuple[Any, ...]] | None = None,
    ad_limits: list[tuple[Any, ...]] | None = None,
    ab_tests: list[tuple[Any, ...]] | None = None,
    video_segments: list[tuple[Any, ...]] | None = None,
    requests_rows: list[dict[str, Any]] | None = None,
) -> Path:
    """Create a complete synthetic dataset directory with all required SQLite DBs."""
    base_dir.mkdir(parents=True, exist_ok=True)
    briefs_dir = base_dir / "campaign_briefs"
    briefs_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in (
        briefs or {"test.md": "# Brief `campaign_1`\nQualifying event: purchase.\n"}
    ).items():
        (briefs_dir / fname).write_text(content, encoding="utf-8")

    def _init_db(filename: str, ddl: str, insert_sql: str, rows: list[tuple[Any, ...]]) -> None:
        db_path = base_dir / filename
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute(ddl)
            if rows:
                conn.executemany(insert_sql, rows)
            conn.commit()
        finally:
            conn.close()

    _init_db(
        "case_scopes.sqlite",
        """CREATE TABLE case_scopes (
            scope_id TEXT, case_id TEXT, country TEXT, region TEXT,
            audience TEXT, platform TEXT, channel TEXT, device TEXT,
            os TEXT, language TEXT, age_band TEXT, eligible INTEGER,
            max_spend_usd REAL
        )""",
        "INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        scopes
        if scopes is not None
        else [
            ("scope_1", "case_1", "US", "North", "all", "Meta", "Feed", "mobile", "iOS", "en", "25-34", 1, 500.0),
        ],
    )
    _init_db(
        "ads.sqlite",
        """CREATE TABLE ads (
            ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT,
            media_path TEXT, ad_source TEXT, brand TEXT
        )""",
        "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
        ads
        if ads is not None
        else [
            ("ad_1", "campaign_1", "Great product", "Shop Now", "", "campaign", "TestBrand"),
        ],
    )
    _init_db(
        "delivery_report.sqlite",
        """CREATE TABLE delivery_report (
            delivery_id TEXT, scope_id TEXT, delivery_date TEXT,
            impressions INTEGER, clicks INTEGER, interactions INTEGER,
            video_starts INTEGER, spend_usd REAL, ad_id TEXT
        )""",
        "INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)",
        deliveries
        if deliveries is not None
        else [
            ("delivery_1", "scope_1", "2026-01-10", 10000, 300, 50, 0, 100.0, "ad_1"),
        ],
    )
    _init_db(
        "outcome_reports.sqlite",
        """CREATE TABLE outcome_reports (
            report_id TEXT, delivery_id TEXT, event TEXT, stage TEXT,
            count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT
        )""",
        "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
        outcomes
        if outcomes is not None
        else [
            ("out_1", "delivery_1", "purchase", "outcome", 10, "2026-01-12", None, "verified"),
        ],
    )
    _init_db(
        "secondary_reports.sqlite",
        """CREATE TABLE secondary_reports (
            report_id TEXT, delivery_id TEXT, metric TEXT,
            numerator INTEGER, denominator INTEGER, window_days INTEGER,
            reported_on TEXT, settles_on TEXT
        )""",
        "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
        secondary
        if secondary is not None
        else [
            ("sec_1", "delivery_1", "refund_rate_pct", 5, 100, 7, "2026-01-12", None),
        ],
    )
    _init_db(
        "ad_limits.sqlite",
        """CREATE TABLE ad_limits (
            limit_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL,
            remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT
        )""",
        "INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)",
        ad_limits if ad_limits is not None else [],
    )
    _init_db(
        "ab_tests.sqlite",
        """CREATE TABLE ab_tests (
            comparison_id TEXT, arm_id TEXT, delivery_id TEXT,
            assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT
        )""",
        "INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)",
        ab_tests if ab_tests is not None else [],
    )
    _init_db(
        "video_segment_metrics.sqlite",
        """CREATE TABLE video_segment_metrics (
            segment_report_id TEXT, delivery_id TEXT, segment_start_ms INTEGER,
            segment_end_ms INTEGER, playbacks_at_start INTEGER, playbacks_at_end INTEGER,
            cta_clicks INTEGER, reported_on TEXT
        )""",
        "INSERT INTO video_segment_metrics VALUES (?,?,?,?,?,?,?,?)",
        video_segments if video_segments is not None else [],
    )

    if requests_rows is not None:
        fieldnames = [
            "case_id",
            "campaign_id",
            "question",
            "as_of",
            "decision_deadline",
            "budget_usd",
            "objective",
            "success_event",
            "outcome_value_usd",
            "incentive_cost_usd",
            "secondary_metric",
            "secondary_operator",
            "secondary_limit_pct",
        ]
        with (base_dir / "marketing_requests.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            for r in requests_rows:
                writer.writerow(r)

    return base_dir


def _make_request(**overrides: Any) -> schemas.RequestRecord:
    base: dict[str, Any] = {
        "case_id": "case_1",
        "campaign_id": "campaign_1",
        "question": "Allocate budget to best performing eligible placement.",
        "as_of": date(2026, 1, 15),
        "decision_deadline": date(2026, 1, 20),
        "budget_usd": Decimal("200"),
        "objective": "cost_per_outcome",
        "success_event": "purchase",
        "outcome_value_usd": None,
        "incentive_cost_usd": Decimal("0"),
        "secondary_metric": "refund_rate_pct",
        "secondary_operator": "<=",
        "secondary_limit_pct": Decimal("8"),
    }
    base.update(overrides)
    return schemas.RequestRecord(**base)


def _request_csv_dict(**overrides: Any) -> dict[str, Any]:
    base = {
        "case_id": "case_1",
        "campaign_id": "campaign_1",
        "question": "Allocate budget to best performing eligible placement.",
        "as_of": "2026-01-15",
        "decision_deadline": "2026-01-20",
        "budget_usd": "200",
        "objective": "cost_per_outcome",
        "success_event": "purchase",
        "outcome_value_usd": "",
        "incentive_cost_usd": "0",
        "secondary_metric": "refund_rate_pct",
        "secondary_operator": "<=",
        "secondary_limit_pct": "8",
    }
    base.update(overrides)
    return base


def _make_output_row_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "case_id": "case_1",
        "allocations_json": json.dumps(
            [{"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 200.0}]
        ),
        "unallocated_budget_usd": "0.0",
        "decision_metrics_json": json.dumps(
            [
                {
                    "ad_variant_id": "ad_1",
                    "scope": {"scope_id": "scope_1"},
                    "spend_usd": 100.0,
                    "qualifying_outcomes": 10,
                    "primary": {
                        "name": "cost_per_outcome",
                        "value": 10.0,
                        "unit": "USD",
                        "status": "confirmed",
                    },
                    "secondary": {
                        "name": "refund_rate_pct",
                        "value": 5.0,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 8.0,
                        "meets_limit": True,
                        "numerator": 5,
                        "denominator": 100,
                    },
                }
            ]
        ),
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps(
            [
                {"source_id": "case_1", "detail": "Request details."},
                {"source_id": "delivery_1", "detail": "Cutoff delivery."},
            ]
        ),
        "rationale": "Funded ad_1 in scope_1 based on confirmed cutoff performance.",
    }
    base.update(overrides)
    return base


def _make_valid_trace(case_id: str = "case_1", as_of: str = "2026-01-15") -> dict[str, Any]:
    return {
        "trace_version": 1,
        "case_id": case_id,
        "as_of": as_of,
        "model": {
            "provider": "codex-cli",
            "name": "gpt-test",
            "prompt_hash": "abc123",
            "temperature": 0,
            "usage": {"calls": 1, "input_tokens": 100, "cached_input_tokens": 20, "output_tokens": 50},
        },
        "tool_calls": [
            {"name": "get_campaign_brief", "args": {"campaign_id": "campaign_1"}, "source_ids": [case_id, "campaign_1"]},
            {"name": "get_case_scopes_and_limits", "args": {}, "source_ids": [case_id, "scope_1"]},
            {"name": "query_performance_at_cutoff", "args": {}, "source_ids": [case_id, "delivery_1", "ad_1"]},
            {"name": "query_ab_tests", "args": {}, "source_ids": [case_id]},
            {"name": "query_video_segments", "args": {}, "source_ids": [case_id]},
            {"name": "validate_allocation", "args": {"allocations": []}, "source_ids": [case_id, "ad_1", "scope_1"]},
        ],
        "retrieved_source_ids": [case_id, "campaign_1", "scope_1", "delivery_1", "ad_1"],
        "metrics": [
            {
                "ad_id": "ad_1",
                "scope_id": "scope_1",
                "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                "secondary": {
                    "name": "refund_rate_pct",
                    "value": 5.0,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 8.0,
                    "meets_limit": True,
                },
            }
        ],
        "final": {
            "allocations": [{"ad_variant_id": "ad_1", "scope_id": "scope_1", "allocation_usd": 200.0}],
            "unallocated_budget_usd": 0.0,
        },
        "allocation_validation": {"passed": True, "errors": []},
        "cache_key": "cache-key-1",
    }


def _write_temp_png(path: Path, color: tuple[int, int, int] = (20, 120, 220)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 48), color)
    img.save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ===========================================================================
# 1. loaders.py tests
# ===========================================================================


class TestLoaders(unittest.TestCase):
    def test_real_dataset_loading(self) -> None:
        store = loaders.DatasetStore(loaders.DEFAULT_DATASET_DIR)
        self.assertGreater(len(store.briefs), 0)
        self.assertGreater(len(store.scopes_by_id), 0)
        self.assertGreater(len(store.ads_by_id), 0)
        self.assertGreater(len(store.deliveries_by_id), 0)
        self.assertGreater(len(store.outcomes_by_delivery), 0)
        self.assertGreater(len(store.secondary_by_delivery), 0)
        self.assertGreater(len(store.ad_limits_by_pair), 0)
        self.assertGreater(len(store.ab_tests_by_id), 0)
        self.assertGreater(len(store.video_segments_by_delivery), 0)
        reqs = store.load_requests(loaders.DEFAULT_DATASET_DIR / "marketing_requests.csv")
        sample_reqs = store.load_requests(loaders.DEFAULT_DATASET_DIR / "sample_marketing_requests.csv")
        self.assertGreater(len(reqs), 0)
        self.assertEqual(len(sample_reqs), 37)

    def test_parse_decimal_rejects_nan_and_infinities(self) -> None:
        for bad in ("NaN", "nan", "sNaN", "Infinity", "-Infinity", "inf", "-inf", "+inf", float("nan"), float("inf"), float("-inf"), "", "   ", "abc", None):
            self.assertIsNone(loaders.parse_decimal(bad), f"Expected None for {bad!r}")
        self.assertEqual(loaders.parse_decimal("1,234.50"), Decimal("1234.50"))
        self.assertEqual(loaders.parse_decimal("-42.25"), Decimal("-42.25"))
        self.assertEqual(loaders.parse_decimal(0), Decimal("0"))

    def test_sqlite_uri_loading_with_special_chars_in_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="loader-special-") as tmp:
            # Windows NTFS forbids '?' in filesystem paths, while '#', '%', and spaces are valid.
            dir_name = "dir #1 %20 with spaces" if os.name == "nt" else "dir #1 ?q=2 %20 with spaces"
            special_dir = Path(tmp) / dir_name
            _create_synthetic_dataset(
                special_dir,
                requests_rows=[_request_csv_dict()],
            )
            store = loaders.DatasetStore(special_dir)
            self.assertIn("scope_1", store.scopes_by_id)
            self.assertIn("delivery_1", store.deliveries_by_id)
            self.assertEqual(len(store.load_requests(special_dir / "marketing_requests.csv")), 1)
            # Also verify independent_review URI loader handles the same special-char path
            ir_data = independent_review.Data(dataset_dir=special_dir)
            self.assertIn("scope_1", ir_data.scopes)
            self.assertIn("delivery_1", ir_data.deliveries)

            # Verify URI percent-encoding for ALL four special characters ('#', '?', '%', space)
            # including '?' on Windows where NTFS cannot create a literal '?' folder.
            fake_path = Path(tmp) / "dir #1 ?q=2 %20 space" / "ads.sqlite"
            seen_uris: list[str] = []

            def fake_connect(database: str, *, uri: bool = False, **kwargs: Any):
                self.assertTrue(uri)
                seen_uris.append(database)
                return mock.MagicMock()

            with mock.patch.object(loaders.sqlite3, "connect", side_effect=fake_connect):
                loaders._connect_ro(fake_path)
            with mock.patch.object(independent_review.sqlite3, "connect", side_effect=fake_connect):
                independent_review.load_db(fake_path.parent, fake_path.name)

            self.assertEqual(len(seen_uris), 2)
            for uri in seen_uris:
                self.assertTrue(uri.startswith("file:///"), uri)
                self.assertTrue(uri.endswith("?mode=ro"), uri)
                uri_body = uri[: -len("?mode=ro")]
                self.assertIn("%23", uri_body)
                self.assertIn("%3F", uri_body)
                self.assertIn("%25", uri_body)
                self.assertIn("%20", uri_body)
                self.assertNotIn("#", uri_body)
                self.assertNotIn("?", uri_body)

    def test_ad_limit_source_dates_uses_max_of_effective_and_reported(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ad-limit-dates-") as tmp:
            ds = _create_synthetic_dataset(
                Path(tmp),
                ad_limits=[
                    ("lim_eff_later", "scope_1", "ad_1", 100.0, None, "2026-01-20", "2026-01-10", "effective later"),
                    ("lim_rep_later", "scope_1", "ad_1", 100.0, None, "2026-01-05", "2026-01-18", "reported later"),
                ],
            )
            store = loaders.DatasetStore(ds)
            self.assertEqual(store.source_dates["lim_eff_later"], ("ad_limit", date(2026, 1, 20)))
            self.assertEqual(store.source_dates["lim_rep_later"], ("ad_limit", date(2026, 1, 18)))

    def test_bad_sqlite_rows_raise_value_error_even_under_optimize(self) -> None:
        cases = [
            ("deliveries", [("delivery_bad", "scope_1", None, 100, 10, 0, 0, 10.0, "ad_1")]),
            ("outcomes", [("out_bad", "delivery_1", "purchase", "outcome", 1, "", None, "x")]),
            ("secondary", [("sec_bad", "delivery_1", "refund_rate_pct", 1, 10, 7, None, None)]),
            ("ad_limits", [("lim_bad1", "scope_1", "ad_1", 50.0, None, None, "2026-01-10", "missing eff")]),
            ("ad_limits", [("lim_bad2", "scope_1", "ad_1", 50.0, None, "2026-01-10", "", "missing rep")]),
            ("ab_tests", [("cmp_bad", "arm_a", "delivery_1", "rand", "copy", "scope", None)]),
            ("video_segments", [("seg_bad", "delivery_1", 0, 3000, 100, 80, 5, "")]),
        ]
        for field_name, bad_rows in cases:
            with self.subTest(field=field_name):
                with tempfile.TemporaryDirectory(prefix=f"bad-{field_name}-") as tmp:
                    ds = _create_synthetic_dataset(Path(tmp), **{field_name: bad_rows})
                    with self.assertRaises(ValueError):
                        loaders.DatasetStore(ds)

    def test_load_requests_rejects_negative_budget_missing_columns_and_bad_rows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bad-req-") as tmp:
            ds = _create_synthetic_dataset(Path(tmp))
            store = loaders.DatasetStore(ds)

            # Missing required column
            missing_col_csv = Path(tmp) / "missing_col.csv"
            missing_col_csv.write_text("case_id,campaign_id,question\ncase_1,campaign_1,Q?\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                store.load_requests(missing_col_csv)

            # Negative budget
            neg_csv = Path(tmp) / "neg_budget.csv"
            row = _request_csv_dict(budget_usd="-10.00")
            with neg_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row.keys()))
                w.writeheader()
                w.writerow(row)
            with self.assertRaises(ValueError):
                store.load_requests(neg_csv)

            # NaN budget
            nan_csv = Path(tmp) / "nan_budget.csv"
            row_nan = _request_csv_dict(budget_usd="NaN")
            with nan_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row_nan.keys()))
                w.writeheader()
                w.writerow(row_nan)
            with self.assertRaises(ValueError):
                store.load_requests(nan_csv)

            # Missing case_id
            no_cid_csv = Path(tmp) / "no_cid.csv"
            row_nc = _request_csv_dict(case_id="  ")
            with no_cid_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row_nc.keys()))
                w.writeheader()
                w.writerow(row_nc)
            with self.assertRaises(ValueError):
                store.load_requests(no_cid_csv)

            # Missing as_of
            no_asof_csv = Path(tmp) / "no_asof.csv"
            row_na = _request_csv_dict(as_of="")
            with no_asof_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row_na.keys()))
                w.writeheader()
                w.writerow(row_na)
            with self.assertRaises(ValueError):
                store.load_requests(no_asof_csv)

            # Invalid secondary_limit_pct
            bad_sec_csv = Path(tmp) / "bad_sec.csv"
            row_bs = _request_csv_dict(secondary_limit_pct="Infinity")
            with bad_sec_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row_bs.keys()))
                w.writeheader()
                w.writerow(row_bs)
            with self.assertRaises(ValueError):
                store.load_requests(bad_sec_csv)


# ===========================================================================
# 2. schemas.py tests
# ===========================================================================


class TestSchemas(unittest.TestCase):
    def _valid_plan_dict(self) -> dict[str, Any]:
        return {
            "allocations_json": [
                {"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 150.0}
            ],
            "unallocated_budget_usd": 50.0,
            "decision_metrics_json": [
                {
                    "ad_variant_id": "ad_1",
                    "scope": {"scope_id": "scope_1"},
                    "spend_usd": 100.0,
                    "qualifying_outcomes": 10,
                    "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "refund_rate_pct",
                        "value": 5.0,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 8.0,
                        "meets_limit": True,
                        "numerator": 5,
                        "denominator": 100,
                    },
                }
            ],
            "creative_recommendations_json": [
                {"ad_variant_id": "ad_1", "element": "cta", "proposed_change": "Clarify offer"}
            ],
            "comparisons_json": [
                {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": ["ad_1", "ad_2"],
                    "varied": ["cta"],
                    "held_fixed": ["scope_1"],
                    "decision_rule": "Adopt lower CPO if refund <= 8%",
                    "estimated_cost_usd": 40.0,
                    "available_for_test_usd": 50.0,
                    "fits_budget": True,
                    "fits_deadline": True,
                }
            ],
            "evidence_refs_json": [{"source_id": "case_1", "detail": "Request."}],
            "rationale": "Valid plan.",
        }

    def test_accepts_valid_plan(self) -> None:
        plan = schemas.AgentPlanOutput.model_validate(self._valid_plan_dict())
        self.assertEqual(plan.unallocated_budget_usd, 50.0)
        self.assertEqual(len(plan.allocations_json), 1)
        # Zero unallocated budget is valid
        d = self._valid_plan_dict()
        d["unallocated_budget_usd"] = 0.0
        plan_zero = schemas.AgentPlanOutput.model_validate(d)
        self.assertEqual(plan_zero.unallocated_budget_usd, 0.0)

    def test_rejects_nan_inf_and_negative_unallocated(self) -> None:
        non_finite = [float("nan"), float("inf"), float("-inf")]

        # Negative unallocated_budget_usd
        d = self._valid_plan_dict()
        d["unallocated_budget_usd"] = -0.01
        with self.assertRaises(ValidationError):
            schemas.AgentPlanOutput.model_validate(d)

        # Non-finite values on every numeric field
        for bad_val in non_finite:
            with self.subTest(field="unallocated_budget_usd", val=bad_val):
                d = self._valid_plan_dict()
                d["unallocated_budget_usd"] = bad_val
                with self.assertRaises(ValidationError):
                    schemas.AgentPlanOutput.model_validate(d)

            with self.subTest(field="allocation_usd", val=bad_val):
                d = self._valid_plan_dict()
                d["allocations_json"][0]["allocation_usd"] = bad_val
                with self.assertRaises(ValidationError):
                    schemas.AgentPlanOutput.model_validate(d)

            with self.subTest(field="spend_usd", val=bad_val):
                d = self._valid_plan_dict()
                d["decision_metrics_json"][0]["spend_usd"] = bad_val
                with self.assertRaises(ValidationError):
                    schemas.AgentPlanOutput.model_validate(d)

            with self.subTest(field="primary.value", val=bad_val):
                d = self._valid_plan_dict()
                d["decision_metrics_json"][0]["primary"]["value"] = bad_val
                with self.assertRaises(ValidationError):
                    schemas.AgentPlanOutput.model_validate(d)

            with self.subTest(field="secondary.value", val=bad_val):
                d = self._valid_plan_dict()
                d["decision_metrics_json"][0]["secondary"]["value"] = bad_val
                with self.assertRaises(ValidationError):
                    schemas.AgentPlanOutput.model_validate(d)

            with self.subTest(field="secondary.limit", val=bad_val):
                d = self._valid_plan_dict()
                d["decision_metrics_json"][0]["secondary"]["limit"] = bad_val
                with self.assertRaises(ValidationError):
                    schemas.AgentPlanOutput.model_validate(d)

            with self.subTest(field="estimated_cost_usd", val=bad_val):
                d = self._valid_plan_dict()
                d["comparisons_json"][0]["estimated_cost_usd"] = bad_val
                with self.assertRaises(ValidationError):
                    schemas.AgentPlanOutput.model_validate(d)

            with self.subTest(field="available_for_test_usd", val=bad_val):
                d = self._valid_plan_dict()
                d["comparisons_json"][0]["available_for_test_usd"] = bad_val
                with self.assertRaises(ValidationError):
                    schemas.AgentPlanOutput.model_validate(d)


# ===========================================================================
# 3. evidence.py tests
# ===========================================================================


class TestEvidence(unittest.TestCase):
    def test_format_ms_range_rollover_and_fractional(self) -> None:
        self.assertEqual(evidence.format_ms_range(0, 0), "00:00-00:00")
        self.assertEqual(evidence.format_ms_range(0, 4500), "00:00-00:04.5")
        self.assertEqual(evidence.format_ms_range(59960, 59960), "01:00-01:00")
        self.assertEqual(evidence.format_ms_range(0, 59960), "00:00-01:00")
        self.assertEqual(evidence.format_ms_range(4500, 61200), "00:04.5-01:01.2")

    def test_superseded_pending_report_discarded_when_newer_settled_exists(self) -> None:
        with tempfile.TemporaryDirectory(prefix="superseded-pending-") as tmp:
            ds = _create_synthetic_dataset(
                Path(tmp),
                outcomes=[
                    ("out_pend", "delivery_1", "purchase", "outcome", None, "2026-01-11", "2026-01-20", "pending"),
                    ("out_settled", "delivery_1", "purchase", "outcome", 12, "2026-01-13", None, "final"),
                ],
                secondary=[
                    ("sec_pend", "delivery_1", "refund_rate_pct", None, None, 7, "2026-01-11", "2026-01-20"),
                    ("sec_settled", "delivery_1", "refund_rate_pct", 4, 100, 7, "2026-01-13", None),
                ],
            )
            store = loaders.DatasetStore(ds)
            as_of = date(2026, 1, 15)

            settled_o, pending_o = evidence.get_latest_outcome_state(store, "delivery_1", "purchase", as_of)
            self.assertIsNotNone(settled_o)
            self.assertEqual(settled_o.report_id, "out_settled")
            self.assertIsNone(pending_o)

            settled_s, pending_s = evidence.get_latest_secondary_state(store, "delivery_1", "refund_rate_pct", as_of)
            self.assertIsNotNone(settled_s)
            self.assertEqual(settled_s.report_id, "sec_settled")
            self.assertIsNone(pending_s)

            # And pair metrics should be confirmed (not partial_window)
            req = _make_request(as_of=as_of)
            pm = evidence.compute_pair_metrics(
                store, req, store.scopes_by_id["scope_1"], "ad_1", store.deliveries_by_scope["scope_1"]
            )
            self.assertEqual(pm["primary"]["status"], "confirmed")
            self.assertEqual(pm["secondary"]["status"], "confirmed")

    def test_get_all_latest_outcomes_preserves_settled_funnel_over_pending_placeholder(self) -> None:
        for order_name, rows in [
            (
                "settled_then_pending",
                [
                    ("out_f1", "delivery_1", "add_to_cart", "funnel", 42, "2026-01-11", None, "settled"),
                    ("out_f2", "delivery_1", "add_to_cart", "funnel", None, "2026-01-14", "2026-01-25", "placeholder"),
                ],
            ),
            (
                "pending_then_settled",
                [
                    ("out_f2", "delivery_1", "add_to_cart", "funnel", None, "2026-01-14", "2026-01-25", "placeholder"),
                    ("out_f1", "delivery_1", "add_to_cart", "funnel", 42, "2026-01-11", None, "settled"),
                ],
            ),
        ]:
            with self.subTest(order=order_name):
                with tempfile.TemporaryDirectory(prefix="funnel-") as tmp:
                    ds = _create_synthetic_dataset(Path(tmp), outcomes=rows)
                    store = loaders.DatasetStore(ds)
                    latest = evidence.get_all_latest_outcomes(store, "delivery_1", date(2026, 1, 15))
                    by_event = {o.event: o for o in latest}
                    self.assertIn("add_to_cart", by_event)
                    self.assertEqual(by_event["add_to_cart"].count, 42)
                    self.assertEqual(by_event["add_to_cart"].report_id, "out_f1")

    def test_exact_ratio_secondary_meets_limit_boundary(self) -> None:
        with tempfile.TemporaryDirectory(prefix="exact-ratio-") as tmp:
            ds = _create_synthetic_dataset(
                Path(tmp),
                secondary=[
                    ("sec_8004", "delivery_1", "refund_rate_pct", 8004, 100000, 7, "2026-01-12", None),
                ],
            )
            store = loaders.DatasetStore(ds)
            req = _make_request(secondary_operator="<=", secondary_limit_pct=Decimal("8"))
            pm = evidence.compute_pair_metrics(
                store, req, store.scopes_by_id["scope_1"], "ad_1", store.deliveries_by_scope["scope_1"]
            )
            # Rounds to 8.00%, yet exact 8.004% MUST fail <= 8%!
            self.assertEqual(pm["secondary"]["value"], 8.0)
            self.assertIs(pm["secondary"]["meets_limit"], False)

            # Symmetric test: 7996/100000 = 7.996% rounds to 8.00% yet MUST fail >= 8%
            ds2 = _create_synthetic_dataset(
                Path(tmp) / "ge",
                secondary=[
                    ("sec_7996", "delivery_1", "retention_pct", 7996, 100000, 7, "2026-01-12", None),
                ],
            )
            store2 = loaders.DatasetStore(ds2)
            req_ge = _make_request(
                secondary_metric="retention_pct", secondary_operator=">=", secondary_limit_pct=Decimal("8")
            )
            pm2 = evidence.compute_pair_metrics(
                store2, req_ge, store2.scopes_by_id["scope_1"], "ad_1", store2.deliveries_by_scope["scope_1"]
            )
            self.assertEqual(pm2["secondary"]["value"], 8.0)
            self.assertIs(pm2["secondary"]["meets_limit"], False)

    def test_cost_per_outcome_settled_zero_with_pending_is_pending(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cpo-zero-") as tmp:
            ds = _create_synthetic_dataset(
                Path(tmp),
                deliveries=[
                    ("delivery_1", "scope_1", "2026-01-10", 5000, 100, 0, 0, 50.0, "ad_1"),
                    ("delivery_2", "scope_1", "2026-01-14", 5000, 100, 0, 0, 50.0, "ad_1"),
                ],
                outcomes=[
                    ("out_1", "delivery_1", "purchase", "outcome", 0, "2026-01-12", None, "zero"),
                    ("out_2", "delivery_2", "purchase", "outcome", None, "2026-01-14", "2026-01-22", "pending"),
                ],
            )
            store = loaders.DatasetStore(ds)
            req = _make_request(objective="cost_per_outcome")
            pm = evidence.compute_pair_metrics(
                store, req, store.scopes_by_id["scope_1"], "ad_1", store.deliveries_by_scope["scope_1"]
            )
            self.assertEqual(pm["qualifying_outcomes"], 0)
            self.assertIsNone(pm["primary"]["value"])
            self.assertEqual(pm["primary"]["status"], "pending")

            # Without pending delivery, settled 0 outcomes -> unavailable
            pm_single = evidence.compute_pair_metrics(
                store, req, store.scopes_by_id["scope_1"], "ad_1", [store.deliveries_by_id["delivery_1"]]
            )
            self.assertIsNone(pm_single["primary"]["value"])
            self.assertEqual(pm_single["primary"]["status"], "unavailable")

    def test_parse_signed_contribution_ignores_budget_amounts(self) -> None:
        req = _make_request(
            objective="net_value",
            outcome_value_usd=None,
            question="With $125 budget, ad_09 yields $22 per purchase.",
        )
        self.assertEqual(evidence._parse_signed_contribution_usd(req, None, "ad_09"), Decimal("22"))

        req_neg = _make_request(
            objective="net_value",
            outcome_value_usd=None,
            question="With remaining budget $500; ad_09 yields -$14.50 and ad_10 yields $30.",
        )
        self.assertEqual(evidence._parse_signed_contribution_usd(req_neg, None, "ad_09"), Decimal("-14.50"))
        self.assertEqual(evidence._parse_signed_contribution_usd(req_neg, None, "ad_10"), Decimal("30"))

        # Budget prefix before ad_id should not be grabbed in fallback pattern either
        req_only_budget = _make_request(
            objective="net_value",
            outcome_value_usd=None,
            question="Reserve $125 budget for ad_09.",
        )
        self.assertIsNone(evidence._parse_signed_contribution_usd(req_only_budget, None, "ad_09"))

    def test_build_case_ab_tests_excludes_split_date_and_deduplicates_deliveries(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ab-tests-") as tmp:
            ds = _create_synthetic_dataset(
                Path(tmp),
                ads=[
                    ("ad_1", "campaign_1", "A", "Go", "", "campaign", "B"),
                    ("ad_2", "campaign_1", "B", "Go", "", "campaign", "B"),
                ],
                deliveries=[
                    ("delivery_1", "scope_1", "2026-01-10", 1000, 50, 0, 0, 40.0, "ad_1"),
                    ("delivery_2", "scope_1", "2026-01-10", 1000, 60, 0, 0, 60.0, "ad_2"),
                ],
                outcomes=[
                    ("out_1", "delivery_1", "purchase", "outcome", 4, "2026-01-12", None, "ok"),
                    ("out_2", "delivery_2", "purchase", "outcome", 6, "2026-01-12", None, "ok"),
                ],
                secondary=[
                    ("sec_1", "delivery_1", "refund_rate_pct", 2, 100, 7, "2026-01-12", None),
                    ("sec_2", "delivery_2", "refund_rate_pct", 3, 100, 7, "2026-01-12", None),
                ],
                ab_tests=[
                    # Split-date comparison: arm_a before cutoff, arm_b AFTER cutoff -> MUST exclude entire cmp_split
                    ("cmp_split", "arm_a", "delivery_1", "randomized", "headline", "scope", "2026-01-12"),
                    ("cmp_split", "arm_b", "delivery_2", "randomized", "headline", "scope", "2026-01-20"),
                    # Valid comparison with duplicate delivery row in arm_a -> MUST deduplicate!
                    ("cmp_valid", "arm_a", "delivery_1", "randomized", "cta", "scope", "2026-01-12"),
                    ("cmp_valid", "arm_a", "delivery_1", "randomized", "cta", "scope", "2026-01-13"),
                    ("cmp_valid", "arm_b", "delivery_2", "randomized", "cta", "scope", "2026-01-12"),
                ],
            )
            store = loaders.DatasetStore(ds)
            req = _make_request(as_of=date(2026, 1, 15))
            res = evidence.build_case_ab_tests(store, req)
            cids = [c["comparison_id"] for c in res["comparisons"]]
            self.assertNotIn("cmp_split", cids)
            self.assertEqual(cids, ["cmp_valid"])
            arm_a = [a for a in res["comparisons"][0]["arms"] if a["arm_id"] == "arm_a"][0]
            self.assertEqual(arm_a["delivery_ids"], ["delivery_1"])
            self.assertEqual(arm_a["pooled_metrics"]["spend_usd"], 40.0)
            self.assertEqual(arm_a["pooled_metrics"]["impressions"], 1000)
            self.assertEqual(arm_a["pooled_metrics"]["qualifying_outcomes"], 4)


# ===========================================================================
# 4. media.py & creative_vision.py tests
# ===========================================================================


class TestMediaAndCreativeVision(unittest.TestCase):
    def test_safe_path_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="safe-path-") as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            ok = media._safe_path(root, "media/brand/a.jpg")
            self.assertTrue(root.resolve() in ok.parents)

            for bad in ("../secret.jpg", "../../etc/passwd", "media/../../escape.mp4", str(Path(tmp) / "outside.jpg")):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        media._safe_path(root, bad)

    def test_custom_vision_cache_honored_and_thread_safe_concurrent_reads(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vision-cache-") as tmp:
            tmp_path = Path(tmp)
            img_rel = "media/brand/hero.png"
            sha = _write_temp_png(tmp_path / img_rel)
            ds = _create_synthetic_dataset(
                tmp_path,
                ads=[("ad_img", "campaign_1", "Copy", "Buy", img_rel, "campaign", "Brand")],
            )
            store = loaders.DatasetStore(ds)
            req = _make_request()

            cache_a = tmp_path / "cache_a.json"
            cache_b = tmp_path / "cache_b.json"
            cache_a.write_text(
                json.dumps(
                    {
                        "assets": {
                            img_rel: {
                                "sha256": sha,
                                "dimensions": "64x48",
                                "analysis": {
                                    "visual_summary": "CACHE_A_SUMMARY",
                                    "on_screen_text": "ALPHA",
                                    "text_language": "en",
                                    "key_visual_elements": ["blue box"],
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            cache_b.write_text(
                json.dumps(
                    {
                        "assets": {
                            img_rel: {
                                "sha256": sha,
                                "dimensions": "64x48",
                                "analysis": {
                                    "visual_summary": "CACHE_B_SUMMARY",
                                    "on_screen_text": "BETA",
                                    "text_language": "fr",
                                    "key_visual_elements": ["green circle"],
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            res_a = media.inspect_creative_media(store, req, "ad_img", include_images=False, vision_cache_path=cache_a)
            res_b = media.inspect_creative_media(store, req, "ad_img", include_images=False, vision_cache_path=cache_b)
            self.assertIn("CACHE_A_SUMMARY", res_a["text"])
            self.assertNotIn("CACHE_B_SUMMARY", res_a["text"])
            self.assertIn("CACHE_B_SUMMARY", res_b["text"])
            self.assertNotIn("CACHE_A_SUMMARY", res_b["text"])

            # Concurrent reads across 16 threads alternating between cache_a and cache_b
            def _worker(idx: int) -> tuple[int, str]:
                p = cache_a if idx % 2 == 0 else cache_b
                out = media.inspect_creative_media(store, req, "ad_img", include_images=False, vision_cache_path=p)
                return idx, out["text"]

            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                results = list(ex.map(_worker, range(32)))
            for idx, txt in results:
                expected = "CACHE_A_SUMMARY" if idx % 2 == 0 else "CACHE_B_SUMMARY"
                self.assertIn(expected, txt)

    def test_codex_cached_video_branch_emits_engagement_windows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cached-video-") as tmp:
            tmp_path = Path(tmp)
            vid_rel = "media/brand/clip.mp4"
            vid_path = tmp_path / vid_rel
            vid_path.parent.mkdir(parents=True, exist_ok=True)
            vid_path.write_bytes(b"fake-mp4-bytes-for-hash")
            sha = hashlib.sha256(vid_path.read_bytes()).hexdigest()

            ds = _create_synthetic_dataset(
                tmp_path,
                ads=[("ad_vid", "campaign_1", "Video copy", "Watch", vid_rel, "campaign", "Brand")],
                deliveries=[("delivery_v1", "scope_1", "2026-01-10", 5000, 100, 0, 2000, 80.0, "ad_vid")],
                video_segments=[
                    ("seg_1", "delivery_v1", 0, 4500, 2000, 1500, 35, "2026-01-12"),
                ],
            )
            store = loaders.DatasetStore(ds)
            req = _make_request()

            cache_path = tmp_path / "vid_cache.json"
            cache_path.write_text(
                json.dumps(
                    {
                        "assets": {
                            vid_rel: {
                                "sha256": sha,
                                "duration_seconds": 15.0,
                                "dimensions": "720x1280",
                                "analysis": {
                                    "visual_summary": "Opening product shot",
                                    "on_screen_text": "Try Now",
                                    "text_language": "en",
                                    "key_visual_elements": ["demo"],
                                    "scenes": [{"timestamp_range": "00:00-00:04.5", "description": "Hook"}],
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            res = media.inspect_creative_media(
                store, req, "ad_vid", include_images=False, vision_cache_path=cache_path
            )
            self.assertIn("Engagement window seg_1: 00:00-00:04.5; 1500/2000 viewers remained at the end; CTA clicks=35.", res["text"])
            self.assertIn("seg_1", res["source_ids"])
            self.assertIn("ad_vid", res["source_ids"])
            self.assertEqual(res["images"], [])

    def test_collect_media_tasks_skips_traversal_and_unsupported_extensions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="collect-tasks-") as tmp:
            root = Path(tmp) / "ds"
            outside_img = Path(tmp) / "escape.png"
            _write_temp_png(outside_img)
            valid_img = root / "media" / "ok.png"
            _write_temp_png(valid_img)
            unsupported = root / "media" / "anim.gif"
            unsupported.parent.mkdir(parents=True, exist_ok=True)
            unsupported.write_bytes(b"GIF89a")
            txt_file = root / "media" / "notes.txt"
            txt_file.write_text("hello", encoding="utf-8")

            ds = _create_synthetic_dataset(
                root,
                ads=[
                    ("ad_ok", "campaign_1", "c", "cta", "media/ok.png", "campaign", "B"),
                    ("ad_esc", "campaign_1", "c", "cta", "../escape.png", "campaign", "B"),
                    ("ad_gif", "campaign_1", "c", "cta", "media/anim.gif", "campaign", "B"),
                    ("ad_txt", "campaign_1", "c", "cta", "media/notes.txt", "campaign", "B"),
                    ("ad_miss", "campaign_1", "c", "cta", "media/does_not_exist.jpg", "campaign", "B"),
                ],
            )
            store = loaders.DatasetStore(ds)
            tasks = creative_vision._collect_media_tasks(store)
            self.assertEqual([t["media_path"] for t in tasks], ["media/ok.png"])

    def test_unique_contact_sheet_temp_filenames_for_identical_byte_videos(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ident-vid-") as tmp:
            tmp_path = Path(tmp)
            shared_bytes = b"identical-video-payload-123456"
            sha = hashlib.sha256(shared_bytes).hexdigest()
            v1 = tmp_path / "media" / "a" / "same.mp4"
            v2 = tmp_path / "media" / "b" / "same.mp4"
            v1.parent.mkdir(parents=True, exist_ok=True)
            v2.parent.mkdir(parents=True, exist_ok=True)
            v1.write_bytes(shared_bytes)
            v2.write_bytes(shared_bytes)

            task1 = {
                "media_path": "media/a/same.mp4",
                "full_path": v1,
                "sha256": sha,
                "is_video": True,
                "brands": ["BrandA"],
                "ad_ids": ["ad_1"],
                "segment_ranges_ms": [],
            }
            task2 = {
                "media_path": "media/b/same.mp4",
                "full_path": v2,
                "sha256": sha,
                "is_video": True,
                "brands": ["BrandB"],
                "ad_ids": ["ad_2"],
                "segment_ranges_ms": [],
            }
            sheet_paths: list[Path] = []

            def fake_sheet(video_path: Path, timestamps_ms: list[int], out_path: Path) -> list[dict[str, Any]]:
                sheet_paths.append(out_path)
                return [{"index": 1, "timestamp_ms": 0, "timestamp": "00:00"}]

            def fake_vision(image_path: Path, prompt: str, schema_path: Path, clean_cwd: Path, model: str | None = None):
                return (
                    {
                        "visual_summary": "ok",
                        "on_screen_text": "",
                        "text_language": "none",
                        "key_visual_elements": [],
                        "scenes": [],
                    },
                    {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5},
                )

            with (
                mock.patch.object(creative_vision, "_video_duration_and_size", return_value=(10.0, (360, 640))),
                mock.patch.object(creative_vision, "_make_contact_sheet", side_effect=fake_sheet),
                mock.patch.object(creative_vision, "_run_codex_vision", side_effect=fake_vision),
            ):
                creative_vision.inspect_single_media(task1, tmp_path / "i.json", tmp_path / "v.json", tmp_path, tmp_path)
                creative_vision.inspect_single_media(task2, tmp_path / "i.json", tmp_path / "v.json", tmp_path, tmp_path)

            self.assertEqual(len(sheet_paths), 2)
            self.assertNotEqual(sheet_paths[0], sheet_paths[1])
            self.assertNotEqual(sheet_paths[0].name, sheet_paths[1].name)


# ===========================================================================
# 5. agent.py & main.py tests
# ===========================================================================


class _DummyClient:
    def __init__(self, mode: str, provider: str = "dummy", model: str = "dummy-1") -> None:
        self.mode = mode
        self.provider = provider
        self.model = model

    def close(self) -> None:
        pass


class _FakeAnthropicClient(agent_mod.AnthropicMessagesClient):
    """Subclass of AnthropicMessagesClient that never touches network or env keys."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.model = "claude-test"
        self.base_url = "https://mock.local"
        self.timeout_seconds = 5.0
        self.endpoint = "https://mock.local/v1/messages"
        self.provider = "mock.local"
        self.api_key = "test"
        self.auth_token = None
        self._closed = False
        self._responses = list(responses)
        self.calls_made = 0

    def create(self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], max_tokens: int = 6000) -> dict[str, Any]:
        self.calls_made += 1
        return self._responses.pop(0)

    def close(self) -> None:
        self._closed = True


class TestAgentAndMain(unittest.TestCase):
    def test_mode_specific_system_prompts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="prompts-") as tmp:
            store = loaders.DatasetStore(_create_synthetic_dataset(Path(tmp)))
            ag_dossier = agent_mod.CampaignAgent(store, client=_DummyClient("dossier"))
            ag_loop = agent_mod.CampaignAgent(store, client=_DummyClient("tool_loop"))

            self.assertIn("**Dossier Mode**", ag_dossier.system_prompt)
            self.assertNotIn("**Tool-Calling Mode**", ag_dossier.system_prompt)
            self.assertIn("**Tool-Calling Mode**", ag_loop.system_prompt)
            self.assertNotIn("**Dossier Mode**", ag_loop.system_prompt)
            self.assertNotEqual(ag_dossier.prompt_hash, ag_loop.prompt_hash)

    def test_validate_allocations_all_rejections_and_valid_split_indivisible(self) -> None:
        with tempfile.TemporaryDirectory(prefix="val-alloc-") as tmp:
            ds = _create_synthetic_dataset(
                Path(tmp),
                scopes=[
                    ("scope_ok", "case_1", "US", "N", "all", "Meta", "Feed", "m", "iOS", "en", "25-34", 1, 150.0),
                    ("scope_inelig", "case_1", "US", "S", "all", "Meta", "Feed", "m", "iOS", "en", "25-34", 0, 150.0),
                    ("scope_other", "case_99", "US", "E", "all", "Meta", "Feed", "m", "iOS", "en", "25-34", 1, 150.0),
                ],
                ads=[
                    ("ad_ok", "campaign_1", "c", "cta", "", "campaign", "B"),
                    ("ad_peer", "campaign_1", "c", "cta", "", "peer", "PeerB"),
                    ("ad_other_cmp", "campaign_2", "c", "cta", "", "campaign", "OtherB"),
                    ("ad_indiv", "campaign_1", "c", "cta", "", "campaign", "B"),
                    ("ad_cap0", "campaign_1", "c", "cta", "", "campaign", "B"),
                    ("ad_capneg", "campaign_1", "c", "cta", "", "campaign", "B"),
                    ("ad_nodel", "campaign_1", "c", "cta", "", "campaign", "B"),
                    ("ad_secfail", "campaign_1", "c", "cta", "", "campaign", "B"),
                ],
                deliveries=[
                    ("d_ok", "scope_ok", "2026-01-10", 1000, 50, 0, 0, 50.0, "ad_ok"),
                    ("d_indiv", "scope_ok", "2026-01-10", 1000, 50, 0, 0, 50.0, "ad_indiv"),
                    ("d_cap0", "scope_ok", "2026-01-10", 1000, 50, 0, 0, 50.0, "ad_cap0"),
                    ("d_capneg", "scope_ok", "2026-01-10", 1000, 50, 0, 0, 50.0, "ad_capneg"),
                    ("d_secfail", "scope_ok", "2026-01-10", 1000, 50, 0, 0, 50.0, "ad_secfail"),
                ],
                outcomes=[
                    ("o_ok", "d_ok", "purchase", "outcome", 5, "2026-01-12", None, "ok"),
                    ("o_indiv", "d_indiv", "purchase", "outcome", 5, "2026-01-12", None, "ok"),
                    ("o_cap0", "d_cap0", "purchase", "outcome", 5, "2026-01-12", None, "ok"),
                    ("o_capneg", "d_capneg", "purchase", "outcome", 5, "2026-01-12", None, "ok"),
                    ("o_secfail", "d_secfail", "purchase", "outcome", 5, "2026-01-12", None, "ok"),
                ],
                secondary=[
                    ("s_ok", "d_ok", "refund_rate_pct", 5, 100, 7, "2026-01-12", None),
                    ("s_indiv", "d_indiv", "refund_rate_pct", 5, 100, 7, "2026-01-12", None),
                    ("s_cap0", "d_cap0", "refund_rate_pct", 5, 100, 7, "2026-01-12", None),
                    ("s_capneg", "d_capneg", "refund_rate_pct", 5, 100, 7, "2026-01-12", None),
                    ("s_secfail", "d_secfail", "refund_rate_pct", 12, 100, 7, "2026-01-12", None),
                ],
                ad_limits=[
                    ("lim_indiv", "scope_ok", "ad_indiv", 100.0, 5, "2026-01-01", "2026-01-01", "Indivisible block; no partial booking"),
                    ("lim_cap0", "scope_ok", "ad_cap0", 100.0, 0, "2026-01-01", "2026-01-01", "Sold out"),
                    ("lim_capneg", "scope_ok", "ad_capneg", 100.0, -2, "2026-01-01", "2026-01-01", "Oversold"),
                    ("lim_adcap", "scope_ok", "ad_ok", 120.0, 10, "2026-01-01", "2026-01-01", "Ad cap 120"),
                ],
            )
            store = loaders.DatasetStore(ds)
            req = _make_request(budget_usd=Decimal("140"))
            tools = agent_mod.CaseTools(store, req)

            def _check(allocs: list[dict[str, Any]]) -> dict[str, Any]:
                return tools.validate_allocations(allocs)

            # Negative & zero
            self.assertFalse(_check([{"ad_variant_id": "ad_ok", "scope_id": "scope_ok", "allocation_usd": -10}])["passed"])
            self.assertFalse(_check([{"ad_variant_id": "ad_ok", "scope_id": "scope_ok", "allocation_usd": 0}])["passed"])
            # Peer & wrong campaign
            self.assertFalse(_check([{"ad_variant_id": "ad_peer", "scope_id": "scope_ok", "allocation_usd": 50}])["passed"])
            self.assertFalse(_check([{"ad_variant_id": "ad_other_cmp", "scope_id": "scope_ok", "allocation_usd": 50}])["passed"])
            # Ineligible & wrong case
            self.assertFalse(_check([{"ad_variant_id": "ad_ok", "scope_id": "scope_inelig", "allocation_usd": 50}])["passed"])
            self.assertFalse(_check([{"ad_variant_id": "ad_ok", "scope_id": "scope_other", "allocation_usd": 50}])["passed"])
            # Over ad cap (120) and over budget (140) and over scope cap (150)
            self.assertFalse(_check([{"ad_variant_id": "ad_ok", "scope_id": "scope_ok", "allocation_usd": 125}])["passed"])
            self.assertFalse(
                _check([
                    {"ad_variant_id": "ad_ok", "scope_id": "scope_ok", "allocation_usd": 80},
                    {"ad_variant_id": "ad_indiv", "scope_id": "scope_ok", "allocation_usd": 100},
                ])["passed"]
            )
            # Split wrong indivisible (40 + 40 = 80 != 100)
            res_bad_split = _check([
                {"ad_variant_id": "ad_indiv", "scope_id": "scope_ok", "allocation_usd": 40},
                {"ad_variant_id": "ad_indiv", "scope_id": "scope_ok", "allocation_usd": 40},
            ])
            self.assertFalse(res_bad_split["passed"])
            self.assertTrue(any("indivisible" in e for e in res_bad_split["errors"]))
            # Zero and negative remaining capacity
            self.assertFalse(_check([{"ad_variant_id": "ad_cap0", "scope_id": "scope_ok", "allocation_usd": 50}])["passed"])
            self.assertFalse(_check([{"ad_variant_id": "ad_capneg", "scope_id": "scope_ok", "allocation_usd": 50}])["passed"])
            # No delivery
            self.assertFalse(_check([{"ad_variant_id": "ad_nodel", "scope_id": "scope_ok", "allocation_usd": 50}])["passed"])
            # Secondary failing
            self.assertFalse(_check([{"ad_variant_id": "ad_secfail", "scope_id": "scope_ok", "allocation_usd": 50}])["passed"])

            # Valid split-to-exact indivisible total (40 + 60 = 100) -> PASS!
            res_good_split = _check([
                {"ad_variant_id": "ad_indiv", "scope_id": "scope_ok", "allocation_usd": 40},
                {"ad_variant_id": "ad_indiv", "scope_id": "scope_ok", "allocation_usd": 60},
            ])
            self.assertTrue(res_good_split["passed"], res_good_split["errors"])
            self.assertEqual(res_good_split["allocation_total_usd"], 100.0)
            self.assertEqual(res_good_split["unallocated_budget_usd"], 40.0)

    def test_merge_decision_metrics_preserves_projected_on_historical_pairs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="merge-dm-") as tmp:
            store = loaders.DatasetStore(_create_synthetic_dataset(Path(tmp)))
            req = _make_request()
            tools = agent_mod.CaseTools(store, req)
            tools.performance = evidence.build_case_performance(store, req)
            ag = agent_mod.CampaignAgent(store, client=_DummyClient("dossier"))

            model_metrics = [
                {
                    "ad_variant_id": "ad_1",
                    "scope": {"scope_id": "scope_1"},
                    "spend_usd": 200.0,
                    "qualifying_outcomes": 25,
                    "primary": {"name": "cost_per_outcome", "value": 8.0, "unit": "USD", "status": "projected"},
                    "secondary": {
                        "name": "wrong_name",
                        "value": 6.0,
                        "unit": "percent",
                        "status": "projected",
                        "operator": ">=",
                        "limit": 99.0,
                        "meets_limit": True,
                    },
                }
            ]
            merged = ag._merge_decision_metrics(req, tools, model_metrics)
            self.assertEqual(len(merged), 2)
            statuses = [m["primary"]["status"] for m in merged]
            self.assertEqual(statuses, ["confirmed", "projected"])
            proj = merged[1]
            # Secondary contract fields normalized to request
            self.assertEqual(proj["secondary"]["name"], "refund_rate_pct")
            self.assertEqual(proj["secondary"]["operator"], "<=")
            self.assertEqual(proj["secondary"]["limit"], 8.0)

    def test_clean_creative_recs_drops_invalid_non_null_ad_id_without_coercing_to_none(self) -> None:
        with tempfile.TemporaryDirectory(prefix="clean-cre-") as tmp:
            store = loaders.DatasetStore(_create_synthetic_dataset(Path(tmp)))
            ag = agent_mod.CampaignAgent(store, client=_DummyClient("dossier"))
            raw_recs = [
                {"ad_variant_id": "ad_unknown", "element": "hook", "proposed_change": "Should be dropped"},
                {"ad_variant_id": "ad_1", "element": "cta", "proposed_change": "Dropped because not retrieved"},
                {"ad_variant_id": None, "element": "brief", "proposed_change": "Keep null-ad rec"},
            ]
            cleaned = ag._clean_creative_recs(raw_recs, retrieved={"case_1"})
            self.assertEqual(len(cleaned), 1)
            self.assertIsNone(cleaned[0]["ad_variant_id"])
            self.assertEqual(cleaned[0]["element"], "brief")

            # When ad_1 IS retrieved, it is preserved; ad_unknown is still dropped (never coerced to None)
            cleaned2 = ag._clean_creative_recs(raw_recs, retrieved={"case_1", "ad_1"})
            self.assertEqual([c["ad_variant_id"] for c in cleaned2], ["ad_1", None])

    def test_canonical_comparisons_rejects_negative_cost_preserves_order_and_extras(self) -> None:
        with tempfile.TemporaryDirectory(prefix="canon-cmp-") as tmp:
            store = loaders.DatasetStore(_create_synthetic_dataset(Path(tmp)))
            ag = agent_mod.CampaignAgent(store, client=_DummyClient("dossier"))
            available = {
                "comparisons": [
                    {
                        "comparison_id": "cmp_b",
                        "arms": [
                            {"arm_id": "a1", "changed_element": "copy", "held_fixed": "scope", "pooled_metrics": {"spend_usd": 10.0, "qualifying_outcomes": 2, "primary": {"value": 5.0, "unit": "USD"}, "secondary": {"value": 4.0, "status": "confirmed", "meets_limit": True}}},
                            {"arm_id": "a2", "changed_element": "copy", "held_fixed": "scope", "pooled_metrics": {"spend_usd": 10.0, "qualifying_outcomes": 4, "primary": {"value": 2.5, "unit": "USD"}, "secondary": {"value": 4.0, "status": "confirmed", "meets_limit": True}}},
                        ],
                    },
                    {
                        "comparison_id": "cmp_a",
                        "arms": [
                            {"arm_id": "b1", "changed_element": "cta", "held_fixed": "scope", "pooled_metrics": {"spend_usd": 20.0, "qualifying_outcomes": 2, "primary": {"value": 10.0, "unit": "USD"}, "secondary": {"value": 3.0, "status": "confirmed", "meets_limit": True}}},
                            {"arm_id": "b2", "changed_element": "cta", "held_fixed": "scope", "pooled_metrics": {"spend_usd": 20.0, "qualifying_outcomes": 5, "primary": {"value": 4.0, "unit": "USD"}, "secondary": {"value": 3.0, "status": "confirmed", "meets_limit": True}}},
                        ],
                    },
                ]
            }
            requested = [
                {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": ["ad_1", "ad_new"],
                    "varied": ["hook"],
                    "held_fixed": ["scope_1"],
                    "decision_rule": "Pick winner",
                    "estimated_cost_usd": -25.0,
                    "duration_days": 5,
                },
                {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": ["ad_1", "ad_new2"],
                    "varied": ["cta"],
                    "held_fixed": ["scope_1"],
                    "decision_rule": "Pick winner 2",
                    "estimated_cost_usd": 30.0,
                    "custom_note": "extra preserved",
                },
            ]
            out = ag._canonical_comparisons(requested, available, unallocated=50.0)
            # Auto-inserted comparisons come first in sorted order (cmp_a then cmp_b)
            self.assertEqual([c["comparison_id"] for c in out[:2]], ["cmp_a", "cmp_b"])
            prop_neg, prop_pos = out[2], out[3]
            self.assertNotIn("estimated_cost_usd", prop_neg)
            self.assertNotIn("fits_budget", prop_neg)
            self.assertEqual(prop_neg["duration_days"], 5)
            self.assertEqual(prop_pos["estimated_cost_usd"], 30.0)
            self.assertEqual(prop_pos["available_for_test_usd"], 50.0)
            self.assertIs(prop_pos["fits_budget"], True)
            self.assertEqual(prop_pos["custom_note"], "extra preserved")

    def test_parse_json_object_survives_brace_prose_before_valid_json(self) -> None:
        raw = 'Notes: {prose} and {not: valid json} before the actual output:\n{"allocations_json": [], "rationale": "ok"}'
        parsed = agent_mod._parse_json_object(raw)
        self.assertEqual(parsed, {"allocations_json": [], "rationale": "ok"})

        fenced = '```json\n{"a": 1, "b": "{nested}"}\n```'
        self.assertEqual(agent_mod._parse_json_object(fenced), {"a": 1, "b": "{nested}"})

        with self.assertRaises(ValueError):
            agent_mod._parse_json_object("Only {broken prose} no json object here")

    def test_codex_exec_client_sums_multiple_turn_completed_events(self) -> None:
        jsonl_stdout = "\n".join(
            [
                json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 25}}),
                json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": '{"step": 1}'}}),
                json.dumps({"type": "turn.completed", "usage": {"input_tokens": 150, "cached_input_tokens": 60, "output_tokens": 35}}),
                json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": '{"final": true}'}}),
            ]
        )
        fake_proc = subprocess.CompletedProcess(args=["codex"], returncode=0, stdout=jsonl_stdout, stderr="")
        with (
            mock.patch.object(agent_mod.shutil, "which", return_value="codex"),
            mock.patch.object(agent_mod.subprocess, "run", return_value=fake_proc),
        ):
            client = agent_mod.CodexExecClient(model="gpt-test")
            try:
                text, usage = client.generate_plan_json(system="sys", user_prompt="usr")
            finally:
                client.close()
        self.assertEqual(text, '{"final": true}')
        self.assertEqual(usage, {"input_tokens": 250, "cached_input_tokens": 100, "output_tokens": 60})

    def test_anthropic_retry_loop_resets_output_plan_on_exception(self) -> None:
        with tempfile.TemporaryDirectory(prefix="anth-retry-") as tmp:
            store = loaders.DatasetStore(_create_synthetic_dataset(Path(tmp)))
            req = _make_request()

            # Attempt 1 returns valid JSON schema that FAILS validate_allocations (allocates over budget 999)
            bad_alloc_plan = {
                "allocations_json": [
                    {"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 999.0}
                ],
                "unallocated_budget_usd": 0.0,
                "decision_metrics_json": [],
                "creative_recommendations_json": [],
                "comparisons_json": [],
                "evidence_refs_json": [],
                "rationale": "Attempt 1 over-budget",
            }
            responses = [
                # First call (triggers orchestrated required retrieval)
                {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 10}, "content": [{"type": "text", "text": json.dumps(bad_alloc_plan)}]},
                # Second call (post orchestrated retrieval, attempt 0 final_text -> valid JSON, fails validation)
                {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 10}, "content": [{"type": "text", "text": json.dumps(bad_alloc_plan)}]},
                # Attempt 1 -> unparseable garbage raises ValueError in _parse_json_object
                {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 10}, "content": [{"type": "text", "text": "not json at all"}]},
                # Attempt 2 -> unparseable garbage again
                {"model": "claude-test", "usage": {"input_tokens": 10, "output_tokens": 10}, "content": [{"type": "text", "text": "still not json"}]},
            ]
            client = _FakeAnthropicClient(responses)
            ag = agent_mod.CampaignAgent(store, client=client)
            row, trace = ag.run_case(req)

            # Because attempt 1 and 2 threw exceptions, output_plan MUST have been reset to None (not stale attempt 0 plan!)
            val_calls = [c for c in trace["tool_calls"] if c["name"] == "validate_allocation"]
            self.assertEqual(len(val_calls), 3)
            self.assertEqual(len(val_calls[0]["args"]["allocations"]), 1)
            self.assertEqual(val_calls[1]["args"]["allocations"], [])
            self.assertEqual(val_calls[2]["args"]["allocations"], [])
            # Final row must be the fail-closed fallback (0 allocated, full budget unallocated)
            self.assertTrue(trace["allocation_validation"].get("fallback"))
            self.assertEqual(row["allocations_json"], [])
            self.assertEqual(row["unallocated_budget_usd"], 200.0)

    def test_safe_case_path_rejects_traversal_and_separators(self) -> None:
        with tempfile.TemporaryDirectory(prefix="safe-case-") as tmp:
            base = Path(tmp)
            ok = cli_main._safe_case_path(base, "case_01")
            self.assertEqual(ok.parent, base.resolve())
            self.assertEqual(ok.name, "case_01.json")
            for bad in ("", ".", "..", "../escape", "..\\escape", "a/b", "a\\b", "case..01"):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        cli_main._safe_case_path(base, bad)

    def test_resume_rejects_stale_hash_corrupt_json_and_fallback_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory(prefix="resume-test-") as tmp:
            tmp_path = Path(tmp)
            reqs = [
                _request_csv_dict(case_id="case_good"),
                _request_csv_dict(case_id="case_stale"),
                _request_csv_dict(case_id="case_corrupt"),
                _request_csv_dict(case_id="case_fallback"),
            ]
            scopes = [
                (f"scope_{i}", cid, "US", "N", "all", "Meta", "Feed", "m", "iOS", "en", "25-34", 1, 500.0)
                for i, cid in enumerate(["case_good", "case_stale", "case_corrupt", "case_fallback"], start=1)
            ]
            ds = _create_synthetic_dataset(tmp_path / "ds", scopes=scopes, requests_rows=reqs)

            trace_dir = tmp_path / "traces"
            ckpt_dir = tmp_path / "traces-rows"
            trace_dir.mkdir()
            ckpt_dir.mkdir()

            dummy_client = _DummyClient(mode="tool_loop", provider="dummy", model="dummy-1")
            tmp_store = loaders.DatasetStore(ds)
            expected_prompt_hash = agent_mod.CampaignAgent(tmp_store, client=dummy_client).prompt_hash

            def _row_obj(cid: str) -> dict[str, Any]:
                return {
                    "case_id": cid,
                    "allocations_json": [],
                    "unallocated_budget_usd": 200.0,
                    "decision_metrics_json": [],
                    "creative_recommendations_json": [],
                    "comparisons_json": [],
                    "evidence_refs_json": [{"source_id": cid, "detail": "ok"}],
                    "rationale": f"Cached {cid}",
                }

            def _trace_obj(cid: str, *, prompt_hash: str = expected_prompt_hash, fallback: bool = False) -> dict[str, Any]:
                t = _make_valid_trace(case_id=cid)
                t["model"]["provider"] = "dummy"
                t["model"]["name"] = "dummy-1"
                t["model"]["prompt_hash"] = prompt_hash
                t["allocation_validation"] = {"passed": True, "errors": [], **({"fallback": True} if fallback else {})}
                return t

            # 1. Valid checkpoint -> should be reused
            cli_main.write_json(ckpt_dir / "case_good.json", _row_obj("case_good"))
            cli_main.write_json(trace_dir / "case_good.json", _trace_obj("case_good"))
            # 2. Stale prompt_hash -> must recompute
            cli_main.write_json(ckpt_dir / "case_stale.json", _row_obj("case_stale"))
            cli_main.write_json(trace_dir / "case_stale.json", _trace_obj("case_stale", prompt_hash="OLD_HASH"))
            # 3. Corrupt JSON -> must recompute
            (ckpt_dir / "case_corrupt.json").write_text("{corrupt", encoding="utf-8")
            (trace_dir / "case_corrupt.json").write_text("{corrupt", encoding="utf-8")
            # 4. Fallback checkpoint -> must recompute
            cli_main.write_json(ckpt_dir / "case_fallback.json", _row_obj("case_fallback"))
            cli_main.write_json(trace_dir / "case_fallback.json", _trace_obj("case_fallback", fallback=True))

            recomputed: list[str] = []

            def fake_run_case(self_agent: Any, req: schemas.RequestRecord):
                recomputed.append(req.case_id)
                row = _row_obj(req.case_id)
                row["rationale"] = f"Recomputed {req.case_id}"
                return row, _trace_obj(req.case_id)

            args = argparse.Namespace(
                requests=ds / "marketing_requests.csv",
                dataset=ds,
                output=tmp_path / "out.csv",
                traces=trace_dir,
                usage_report=tmp_path / "usage.md",
                backend="anthropic",
                model="dummy-1",
                base_url=None,
                reasoning_effort="medium",
                workers=1,
                resume=True,
                vision_cache=tmp_path / "no_cache.json",
                input_price_per_million=None,
                output_price_per_million=None,
                max_requests=0,
            )

            with (
                mock.patch.object(cli_main, "_select_client", return_value=dummy_client),
                mock.patch.object(agent_mod.CampaignAgent, "run_case", new=fake_run_case),
            ):
                rc = cli_main.run(args)

            self.assertEqual(rc, 0)
            self.assertEqual(sorted(recomputed), ["case_corrupt", "case_fallback", "case_stale"])
            with (tmp_path / "out.csv").open(encoding="utf-8", newline="") as fh:
                out_rows = {r["case_id"]: r for r in csv.DictReader(fh)}
            self.assertEqual(out_rows["case_good"]["rationale"], "Cached case_good")
            self.assertEqual(out_rows["case_stale"]["rationale"], "Recomputed case_stale")
            self.assertEqual(out_rows["case_corrupt"]["rationale"], "Recomputed case_corrupt")
            self.assertEqual(out_rows["case_fallback"]["rationale"], "Recomputed case_fallback")

    def test_atomic_write_output_and_write_json(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atomic-") as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "output.csv"
            json_path = tmp_path / "trace.json"

            row = {
                "case_id": "case_1",
                "allocations_json": [{"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 10.0}],
                "unallocated_budget_usd": 0.0,
                "decision_metrics_json": [],
                "creative_recommendations_json": [],
                "comparisons_json": [],
                "evidence_refs_json": [],
                "rationale": "Line 1\r\nLine 2",
            }
            cli_main.write_output(csv_path, [row])
            raw_bytes = csv_path.read_bytes()
            self.assertNotIn(b"\r", raw_bytes)
            self.assertEqual(list(tmp_path.glob("*.tmp")), [])

            # Attempting to write NaN must raise ValueError and preserve existing file intact
            bad_row = dict(row, allocations_json=[{"allocation_usd": float("nan")}])
            with self.assertRaises(ValueError):
                cli_main.write_output(csv_path, [bad_row])
            self.assertEqual(csv_path.read_bytes(), raw_bytes)
            self.assertEqual(list(tmp_path.glob("*.tmp")), [])

            cli_main.write_json(json_path, {"ok": True})
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8")), {"ok": True})
            with self.assertRaises(ValueError):
                cli_main.write_json(json_path, {"bad": float("inf")})
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8")), {"ok": True})
            self.assertEqual(list(tmp_path.glob("*.tmp")), [])

    def test_usage_markdown_codex_and_anthropic(self) -> None:
        md_codex = cli_main.usage_markdown(
            provider="codex-cli",
            model="gpt-6-luna",
            planning_calls=10,
            planning_in=50000,
            planning_cached=20000,
            planning_out=4000,
            vision_usage={
                "provider": "codex-cli",
                "model": "gpt-6-luna",
                "calls": 5,
                "input_tokens": 10000,
                "cached_input_tokens": 0,
                "output_tokens": 1000,
            },
            request_count=10,
            input_rate=None,
            output_rate=None,
            rate_source="Codex subscription",
        )
        self.assertIn("USD 0.000000 incremental API fee", md_codex)
        self.assertIn("Multimodal creative VLM inspection (5 unique local assets)", md_codex)
        self.assertIn("60,000", md_codex)

        md_anth = cli_main.usage_markdown(
            provider="api.anthropic.com",
            model="claude-opus-4-6",
            planning_calls=4,
            planning_in=1_000_000,
            planning_cached=0,
            planning_out=100_000,
            vision_usage=None,
            request_count=2,
            input_rate=Decimal("5"),
            output_rate=Decimal("25"),
            rate_source=cli_main.PRICE_SOURCE,
        )
        # 1M * $5/M + 0.1M * $25/M = $7.50 total, $3.75 per request
        self.assertIn("USD 7.500000", md_anth)
        self.assertIn("USD 3.750000", md_anth)
        self.assertIn("claude-opus-4-6", md_anth)


# ===========================================================================
# 6. evaluation/ & package_submission.py tests
# ===========================================================================


class TestEvaluationAndPackaging(unittest.TestCase):
    def _build_ir_fixture(self, tmp_path: Path, **dataset_overrides: Any):
        defaults = dict(
            scopes=[
                ("scope_1", "case_1", "US", "N", "all", "Meta", "Feed", "m", "iOS", "en", "25-34", 1, 200.0),
                ("scope_zero", "case_1", "US", "S", "all", "Meta", "Feed", "m", "iOS", "en", "25-34", 1, 0.0),
            ],
            ads=[
                ("ad_1", "campaign_1", "c", "cta", "", "campaign", "B"),
                ("ad_peer", "campaign_1", "c", "cta", "", "peer", "Peer"),
                ("ad_other", "campaign_2", "c", "cta", "", "campaign", "Other"),
                ("ad_secfail", "campaign_1", "c", "cta", "", "campaign", "B"),
                ("ad_cap0", "campaign_1", "c", "cta", "", "campaign", "B"),
                ("ad_indiv", "campaign_1", "c", "cta", "", "campaign", "B"),
                ("ad_8004", "campaign_1", "c", "cta", "", "campaign", "B"),
                ("ad_zero_out", "campaign_1", "c", "cta", "", "campaign", "B"),
            ],
            deliveries=[
                ("delivery_1", "scope_1", "2026-01-10", 1000, 50, 0, 0, 100.0, "ad_1"),
                ("delivery_sf", "scope_1", "2026-01-10", 1000, 50, 0, 0, 100.0, "ad_secfail"),
                ("delivery_c0", "scope_1", "2026-01-10", 1000, 50, 0, 0, 100.0, "ad_cap0"),
                ("delivery_in", "scope_1", "2026-01-10", 1000, 50, 0, 0, 100.0, "ad_indiv"),
                ("delivery_8004", "scope_1", "2026-01-10", 100000, 1000, 0, 0, 100.0, "ad_8004"),
                ("delivery_z", "scope_1", "2026-01-10", 1000, 50, 0, 0, 100.0, "ad_zero_out"),
                ("delivery_sz", "scope_zero", "2026-01-10", 1000, 50, 0, 0, 100.0, "ad_1"),
            ],
            outcomes=[
                ("out_1", "delivery_1", "purchase", "outcome", 10, "2026-01-12", None, "ok"),
                ("out_sf", "delivery_sf", "purchase", "outcome", 10, "2026-01-12", None, "ok"),
                ("out_c0", "delivery_c0", "purchase", "outcome", 10, "2026-01-12", None, "ok"),
                ("out_in", "delivery_in", "purchase", "outcome", 10, "2026-01-12", None, "ok"),
                ("out_8004", "delivery_8004", "purchase", "outcome", 10, "2026-01-12", None, "ok"),
                ("out_z", "delivery_z", "purchase", "outcome", 0, "2026-01-12", None, "zero"),
                ("out_sz", "delivery_sz", "purchase", "outcome", 10, "2026-01-12", None, "ok"),
            ],
            secondary=[
                ("sec_1", "delivery_1", "refund_rate_pct", 5, 100, 7, "2026-01-12", None),
                ("sec_sf", "delivery_sf", "refund_rate_pct", 15, 100, 7, "2026-01-12", None),
                ("sec_c0", "delivery_c0", "refund_rate_pct", 5, 100, 7, "2026-01-12", None),
                ("sec_in", "delivery_in", "refund_rate_pct", 5, 100, 7, "2026-01-12", None),
                ("sec_8004", "delivery_8004", "refund_rate_pct", 8004, 100000, 7, "2026-01-12", None),
                ("sec_z", "delivery_z", "refund_rate_pct", 5, 100, 7, "2026-01-12", None),
                ("sec_sz", "delivery_sz", "refund_rate_pct", 5, 100, 7, "2026-01-12", None),
            ],
            ad_limits=[
                ("lim_cap0", "scope_1", "ad_cap0", 0.0, None, "2026-01-01", "2026-01-01", "Frozen"),
                ("lim_indiv", "scope_1", "ad_indiv", 100.0, None, "2026-01-01", "2026-01-01", "Indivisible block"),
                ("lim_future_rep", "scope_1", "ad_1", 50.0, None, "2026-01-01", "2026-01-25", "Reported after cutoff"),
            ],
            requests_rows=[_request_csv_dict()],
        )
        defaults.update(dataset_overrides)
        ds = _create_synthetic_dataset(tmp_path / "ds", **defaults)
        data = independent_review.Data(dataset_dir=ds, requests_path=ds / "marketing_requests.csv")
        lookup = independent_review.iter_source_lookup(data)
        checker = independent_review.CaseChecker(data, lookup)
        return ds, data, checker

    def test_independent_review_case_mutations_fail_and_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ir-mut-") as tmp:
            ds, data, checker = self._build_ir_fixture(Path(tmp))
            req = data.requests["case_1"]

            def _fail_codes(row: dict[str, Any], req_override: dict[str, Any] | None = None) -> set[str]:
                issues = checker.check(req_override or req, row)
                return {i["code"] for i in issues if i["level"] == "FAIL"}

            # Baseline valid row passes with 0 fails
            self.assertEqual(_fail_codes(_make_output_row_dict()), set())

            # 1. Peer ad -> FAIL alloc_peer
            row_peer = _make_output_row_dict(
                allocations_json=json.dumps([{"ad_variant_id": "ad_peer", "scope": {"scope_id": "scope_1"}, "allocation_usd": 200.0}])
            )
            self.assertIn("alloc_peer", _fail_codes(row_peer))

            # 2. Wrong-campaign ad -> FAIL alloc_campaign
            row_cmp = _make_output_row_dict(
                allocations_json=json.dumps([{"ad_variant_id": "ad_other", "scope": {"scope_id": "scope_1"}, "allocation_usd": 200.0}])
            )
            self.assertIn("alloc_campaign", _fail_codes(row_cmp))

            # 3. Funded secondary-limit failure -> FAIL alloc_secondary
            row_sf = _make_output_row_dict(
                allocations_json=json.dumps([{"ad_variant_id": "ad_secfail", "scope": {"scope_id": "scope_1"}, "allocation_usd": 200.0}])
            )
            self.assertIn("alloc_secondary", _fail_codes(row_sf))

            # 4. $0.01 on $0 scope cap and $0.01 on $0 ad cap -> FAIL scope_cap / ad_limit
            row_sc0 = _make_output_row_dict(
                allocations_json=json.dumps([{"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_zero"}, "allocation_usd": 0.01}]),
                unallocated_budget_usd="199.99",
            )
            self.assertIn("scope_cap", _fail_codes(row_sc0))

            row_ac0 = _make_output_row_dict(
                allocations_json=json.dumps([{"ad_variant_id": "ad_cap0", "scope": {"scope_id": "scope_1"}, "allocation_usd": 0.01}]),
                unallocated_budget_usd="199.99",
            )
            self.assertIn("ad_limit", _fail_codes(row_ac0))

            # 5. Split indivisible violation (40 + 40 = 80 on indivisible 100 cap) -> FAIL indivisible
            row_indiv = _make_output_row_dict(
                allocations_json=json.dumps(
                    [
                        {"ad_variant_id": "ad_indiv", "scope": {"scope_id": "scope_1"}, "allocation_usd": 40.0},
                        {"ad_variant_id": "ad_indiv", "scope": {"scope_id": "scope_1"}, "allocation_usd": 40.0},
                    ]
                ),
                unallocated_budget_usd="120.0",
            )
            self.assertIn("indivisible", _fail_codes(row_indiv))

            # 6. ad_limit reported_on > as_of leak in evidence_refs -> FAIL evidence_leak
            row_leak = _make_output_row_dict(
                evidence_refs_json=json.dumps([{"source_id": "lim_future_rep", "detail": "Leaked limit"}])
            )
            self.assertIn("evidence_leak", _fail_codes(row_leak))

            # 7. Exact-ratio 8.004% <= 8% failure (both funded alloc_secondary and secondary_verdict)
            row_8004 = _make_output_row_dict(
                allocations_json=json.dumps([{"ad_variant_id": "ad_8004", "scope": {"scope_id": "scope_1"}, "allocation_usd": 200.0}]),
                decision_metrics_json=json.dumps(
                    [
                        {
                            "ad_variant_id": "ad_8004",
                            "scope": {"scope_id": "scope_1"},
                            "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                            "secondary": {
                                "name": "refund_rate_pct",
                                "value": 8.0,
                                "unit": "percent",
                                "status": "confirmed",
                                "operator": "<=",
                                "limit": 8.0,
                                "meets_limit": True,
                            },
                        }
                    ]
                ),
            )
            codes_8004 = _fail_codes(row_8004)
            self.assertIn("alloc_secondary", codes_8004)
            self.assertIn("secondary_verdict", codes_8004)

            # 8. meets_limit=None on confirmed data -> FAIL secondary_verdict
            row_null_meets = _make_output_row_dict(
                decision_metrics_json=json.dumps(
                    [
                        {
                            "ad_variant_id": "ad_1",
                            "scope": {"scope_id": "scope_1"},
                            "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                            "secondary": {
                                "name": "refund_rate_pct",
                                "value": 5.0,
                                "unit": "percent",
                                "status": "confirmed",
                                "operator": "<=",
                                "limit": 8.0,
                                "meets_limit": None,
                            },
                        }
                    ]
                )
            )
            self.assertIn("secondary_verdict", _fail_codes(row_null_meets))

            # 9. NaN / Infinity -> FAIL
            row_nan = _make_output_row_dict(unallocated_budget_usd="NaN")
            self.assertIn("unallocated", _fail_codes(row_nan))
            row_inf = _make_output_row_dict(
                allocations_json='[{"ad_variant_id":"ad_1","scope":{"scope_id":"scope_1"},"allocation_usd":Infinity}]'
            )
            self.assertIn("alloc_shape", _fail_codes(row_inf))

            # 10. PASS on projected primary + projected secondary
            row_proj = _make_output_row_dict(
                allocations_json="[]",
                unallocated_budget_usd="200.0",
                decision_metrics_json=json.dumps(
                    [
                        {
                            "ad_variant_id": "ad_1",
                            "scope": {"scope_id": "scope_1"},
                            "primary": {"name": "cost_per_outcome", "value": 12.0, "unit": "USD", "status": "projected"},
                            "secondary": {
                                "name": "refund_rate_pct",
                                "value": 6.0,
                                "unit": "percent",
                                "status": "projected",
                                "operator": "<=",
                                "limit": 8.0,
                                "meets_limit": True,
                            },
                        }
                    ]
                ),
            )
            self.assertEqual(_fail_codes(row_proj), set())

            # 11. PASS on confirmed 0 outcomes (both max_confirmed_outcomes and cost_per_outcome)
            req_max = dict(req, objective="max_confirmed_outcomes")
            row_zero_max = _make_output_row_dict(
                allocations_json="[]",
                unallocated_budget_usd="200.0",
                decision_metrics_json=json.dumps(
                    [
                        {
                            "ad_variant_id": "ad_zero_out",
                            "scope": {"scope_id": "scope_1"},
                            "primary": {"name": "max_confirmed_outcomes", "value": 0, "unit": "count", "status": "confirmed"},
                            "secondary": {
                                "name": "refund_rate_pct",
                                "value": 5.0,
                                "unit": "percent",
                                "status": "confirmed",
                                "operator": "<=",
                                "limit": 8.0,
                                "meets_limit": True,
                            },
                        }
                    ]
                ),
            )
            self.assertEqual(_fail_codes(row_zero_max, req_override=req_max), set())

            row_zero_cpo = _make_output_row_dict(
                allocations_json="[]",
                unallocated_budget_usd="200.0",
                decision_metrics_json=json.dumps(
                    [
                        {
                            "ad_variant_id": "ad_zero_out",
                            "scope": {"scope_id": "scope_1"},
                            "primary": {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "unavailable"},
                            "secondary": {
                                "name": "refund_rate_pct",
                                "value": 5.0,
                                "unit": "percent",
                                "status": "confirmed",
                                "operator": "<=",
                                "limit": 8.0,
                                "meets_limit": True,
                            },
                        }
                    ]
                ),
            )
            self.assertEqual(_fail_codes(row_zero_cpo), set())

    def test_independent_review_csv_level_mutations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ir-csv-") as tmp:
            tmp_path = Path(tmp)
            ds, _, _ = self._build_ir_fixture(tmp_path)

            def _run_ir(csv_content: str, encoding: str = "utf-8") -> tuple[int, dict[str, Any]]:
                out_csv = tmp_path / "out.csv"
                rep_json = tmp_path / "rep.json"
                out_csv.write_text(csv_content, encoding=encoding)
                ns = argparse.Namespace(
                    dataset=str(ds),
                    requests=str(ds / "marketing_requests.csv"),
                    output=str(out_csv),
                    report=str(rep_json),
                    traces="",
                )
                rc = independent_review.run(ns)
                return rc, json.loads(rep_json.read_text(encoding="utf-8"))

            # Empty CSV -> FAIL empty_output
            rc, rep = _run_ir("")
            self.assertEqual(rc, 1)
            self.assertIn("empty_output", {i["code"] for i in rep["issues"]})

            # Short CSV row -> FAIL csv_columns
            hdr = ",".join(independent_review.EXPECTED_HEADER)
            rc, rep = _run_ir(f"{hdr}\ncase_1,[],0.0\n")
            self.assertEqual(rc, 1)
            self.assertIn("csv_columns", {i["code"] for i in rep["issues"]})

            # Duplicate case_id -> FAIL duplicate_case
            row = _make_output_row_dict()
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=independent_review.EXPECTED_HEADER, lineterminator="\n")
            w.writeheader()
            w.writerow(row)
            w.writerow(row)
            rc, rep = _run_ir(buf.getvalue())
            self.assertEqual(rc, 1)
            self.assertIn("duplicate_case", {i["code"] for i in rep["issues"]})

            # BOM CSV (utf-8-sig) -> PASS cleanly (no header mismatch)
            buf_ok = io.StringIO()
            w2 = csv.DictWriter(buf_ok, fieldnames=independent_review.EXPECTED_HEADER, lineterminator="\n")
            w2.writeheader()
            w2.writerow(row)
            rc, rep = _run_ir(buf_ok.getvalue(), encoding="utf-8-sig")
            self.assertEqual(rc, 0, rep["issues"])

    def test_trace_audit_mutations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ta-mut-") as tmp:
            tmp_path = Path(tmp)
            req_csv = tmp_path / "reqs.csv"
            out_csv = tmp_path / "out.csv"
            traces_dir = tmp_path / "traces"
            traces_dir.mkdir()
            rep_json = tmp_path / "ta_rep.json"

            req_rows = [
                _request_csv_dict(case_id="case_missing_out"),
                _request_csv_dict(case_id="../escape"),
                _request_csv_dict(case_id="case_bad_items"),
                _request_csv_dict(case_id="case_unalloc_none"),
            ]
            with req_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(req_rows[0].keys()), lineterminator="\n")
                w.writeheader()
                w.writerows(req_rows)

            out_rows = [
                # case_missing_out intentionally omitted (must produce output_missing, NO KeyError)
                _make_output_row_dict(case_id="../escape"),
                _make_output_row_dict(
                    case_id="case_bad_items",
                    allocations_json='["not-a-dict"]',
                    decision_metrics_json='[123]',
                    creative_recommendations_json='["bad"]',
                    evidence_refs_json='[null]',
                ),
                _make_output_row_dict(
                    case_id="case_unalloc_none",
                    allocations_json="[]",
                    unallocated_budget_usd="not_a_number",
                ),
            ]
            with out_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=independent_review.EXPECTED_HEADER, lineterminator="\n")
                w.writeheader()
                w.writerows(out_rows)

            # Trace for case_bad_items with non-dict tool_calls / metrics / final.allocations (NO AttributeError)
            tr_bad = _make_valid_trace(case_id="case_bad_items")
            tr_bad["tool_calls"].append("not-a-dict-call")
            tr_bad["metrics"].append("not-a-dict-metric")
            tr_bad["final"]["allocations"].append("not-a-dict-alloc")
            (traces_dir / "case_bad_items.json").write_text(json.dumps(tr_bad), encoding="utf-8")

            # Trace for case_unalloc_none has numeric unallocated_budget_usd=200.0 vs output None
            tr_unalloc = _make_valid_trace(case_id="case_unalloc_none")
            tr_unalloc["final"]["allocations"] = []
            tr_unalloc["final"]["unallocated_budget_usd"] = 200.0
            (traces_dir / "case_unalloc_none.json").write_text(json.dumps(tr_unalloc), encoding="utf-8")

            ns = argparse.Namespace(
                requests=str(req_csv),
                output=str(out_csv),
                traces=str(traces_dir),
                report=str(rep_json),
                skip_missing=False,
            )
            rc = trace_audit.run(ns)
            self.assertEqual(rc, 1)
            rep = json.loads(rep_json.read_text(encoding="utf-8"))
            by_case_codes: dict[str, set[str]] = {}
            for issue in rep["issues"]:
                if issue["level"] == "FAIL":
                    by_case_codes.setdefault(issue["case_id"], set()).add(issue["code"])

            self.assertIn("output_missing", by_case_codes.get("case_missing_out", set()))
            self.assertIn("trace_path", by_case_codes.get("../escape", set()))
            self.assertIn("json_items", by_case_codes.get("case_bad_items", set()))
            self.assertIn("trace_tool_shape", by_case_codes.get("case_bad_items", set()))
            self.assertIn("trace_metrics", by_case_codes.get("case_bad_items", set()))
            self.assertIn("trace_final", by_case_codes.get("case_bad_items", set()))
            self.assertIn("trace_unalloc_mismatch", by_case_codes.get("case_unalloc_none", set()))

    def test_evaluation_main_end_to_end_on_sample_run(self) -> None:
        sample_requests = REPO_ROOT / "dataset" / "sample_marketing_requests.csv"
        sample_output = REPO_ROOT / "challenge-artifacts" / "sample_output_run.csv"
        sample_traces = REPO_ROOT / "challenge-artifacts" / "sample-traces"
        self.assertTrue(sample_requests.is_file())
        self.assertTrue(sample_output.is_file())
        self.assertTrue(sample_traces.is_dir())

        with tempfile.TemporaryDirectory(prefix="eval-e2e-") as tmp:
            tmp_path = Path(tmp)
            report_md = tmp_path / "evaluation.md"
            scratch_dir = tmp_path / "scratch"
            report, json_path = eval_main.make_report(
                sample_requests,
                sample_output,
                sample_traces,
                report_md,
                None,
                scratch_dir,
                dataset_dir=REPO_ROOT / "dataset",
            )
            self.assertTrue(report_md.is_file())
            self.assertTrue(Path(json_path).is_file())
            self.assertEqual(report["summary"]["requested_cases"], 37)
            self.assertEqual(report["summary"]["output_cases"], 37)
            self.assertEqual(report["summary"]["fail"], 0, report["summary"])
            self.assertEqual(len(report["verdicts"]), 37)

    def test_package_submission_blocks_forbidden_files_and_zip_slip(self) -> None:
        # Direct filename & zip-slip predicate checks
        for bad_name in ("offline_generate.py", ".env", ".env.secret", "prod.env", "cert.key", "priv.pem"):
            self.assertTrue(package_submission._is_forbidden_filename(bad_name), f"Should block {bad_name}")
        self.assertFalse(package_submission._is_forbidden_filename("main.py"))

        for slip in ("../evil.py", "a/../../evil.py", "/etc/passwd", "dir\\evil.py", "C:evil.py", ""):
            self.assertTrue(package_submission._is_zip_slip_path(slip), f"Should reject zip-slip {slip!r}")
        self.assertFalse(package_submission._is_zip_slip_path("evaluation/evaluation.md"))

        with tempfile.TemporaryDirectory(prefix="pkg-test-") as tmp:
            tmp_path = Path(tmp)
            fake_source = tmp_path / "code"
            fake_stage = tmp_path / "stage"
            fake_archive = tmp_path / "code.zip"
            (fake_source / "evaluation").mkdir(parents=True)

            # Populate minimal valid source + forbidden files
            (fake_source / "SOLUTION_README.md").write_text("# README\n", encoding="utf-8")
            (fake_source / "requirements.txt").write_text("pydantic\n", encoding="utf-8")
            (fake_source / "main.py").write_text("print('ok')\n", encoding="utf-8")
            (fake_source / "agent.py").write_text("# agent\n", encoding="utf-8")
            (fake_source / "evaluation" / "main.py").write_text("# eval\n", encoding="utf-8")
            (fake_source / "evaluation" / "independent_review.py").write_text("# ir\n", encoding="utf-8")
            (fake_source / "evaluation" / "trace_audit.py").write_text("# ta\n", encoding="utf-8")
            # Forbidden files in source MUST be excluded by copy_source()
            (fake_source / "offline_generate.py").write_text("# secret offline\n", encoding="utf-8")
            (fake_source / ".env.secret").write_text("API_KEY=123\n", encoding="utf-8")
            (fake_source / "server.key").write_text("PRIVATE KEY\n", encoding="utf-8")

            with (
                mock.patch.object(package_submission, "SOURCE", fake_source),
                mock.patch.object(package_submission, "STAGE", fake_stage),
                mock.patch.object(package_submission, "ARCHIVE", fake_archive),
            ):
                package_submission.copy_source()
                staged_rel = {p.relative_to(fake_stage).as_posix() for p in fake_stage.rglob("*") if p.is_file()}
                self.assertNotIn("offline_generate.py", staged_rel)
                self.assertNotIn(".env.secret", staged_rel)
                self.assertNotIn("server.key", staged_rel)
                self.assertIn("README.md", staged_rel)

                # Add required evaluation reports for verify_archive
                (fake_stage / "evaluation" / "evaluation.md").write_text("# eval\n", encoding="utf-8")
                (fake_stage / "evaluation" / "usage_report.md").write_text("# usage\n", encoding="utf-8")

                # Helper to build archive with one extra injected entry and verify rejection
                for bad_member, expected_msg in [
                    ("offline_generate.py", "excluded files"),
                    (".env.secret", "excluded files"),
                    ("certs/api.key", "excluded files"),
                    ("../zip_slip.py", "zip-slip"),
                    ("/abs_evil.py", "zip-slip"),
                ]:
                    with self.subTest(bad_member=bad_member):
                        if fake_archive.exists():
                            fake_archive.unlink()
                        package_submission.make_archive()
                        with zipfile.ZipFile(fake_archive, "a") as zf:
                            zf.writestr(bad_member, "bad")
                        with self.assertRaises(ValueError) as ctx:
                            package_submission.verify_archive()
                        self.assertIn(expected_msg, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
