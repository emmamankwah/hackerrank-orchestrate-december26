"""Read-only loaders for dataset CSVs, campaign briefs, and SQLite tables."""

from __future__ import annotations

import contextlib
import csv
import re
import sqlite3
import sys
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional


def _configure_csv_field_limit() -> None:
    limit = min(sys.maxsize, 2**31 - 1)
    while limit >= 64 * 1024 * 1024:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


_configure_csv_field_limit()

from schemas import (
    ABTestArmRow,
    AdLimitRule,
    AdRecord,
    CaseScope,
    DeliveryRecord,
    OutcomeReport,
    RequestRecord,
    SecondaryReport,
    VideoSegmentMetric,
)

def find_repo_root(start: Path | None = None) -> Path:
    origin = (start or Path(__file__)).resolve()
    candidates = [origin, *origin.parents]
    for candidate in candidates:
        if (candidate / "dataset" / "marketing_requests.csv").is_file():
            return candidate
    cwd = Path.cwd().resolve()
    for candidate in [cwd, *cwd.parents]:
        if (candidate / "dataset" / "marketing_requests.csv").is_file():
            return candidate
    return cwd


REPO_ROOT = find_repo_root()
DEFAULT_DATASET_DIR = REPO_ROOT / "dataset"


def parse_date(value: Optional[str]) -> Optional[date]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return date.fromisoformat(text[:10])


def parse_decimal(value: object) -> Optional[Decimal]:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if text == "":
        return None
    try:
        result = Decimal(text)
    except InvalidOperation:
        return None
    return result if result.is_finite() else None


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


class DatasetStore:
    """In-memory indexed read-only store loaded from dataset/."""

    def __init__(self, dataset_dir: Path = DEFAULT_DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.briefs: dict[str, str] = {}
        self.brief_paths: dict[str, Path] = {}
        self.scopes_by_id: dict[str, CaseScope] = {}
        self.scopes_by_case: dict[str, list[CaseScope]] = {}
        self.ads_by_id: dict[str, AdRecord] = {}
        self.ads_by_campaign: dict[str, list[AdRecord]] = {}
        self.deliveries_by_id: dict[str, DeliveryRecord] = {}
        self.deliveries_by_scope: dict[str, list[DeliveryRecord]] = {}
        self.deliveries_by_pair: dict[tuple[str, str], list[DeliveryRecord]] = {}
        self.deliveries_by_ad: dict[str, list[DeliveryRecord]] = {}
        self.outcomes_by_delivery: dict[str, list[OutcomeReport]] = {}
        self.secondary_by_delivery: dict[str, list[SecondaryReport]] = {}
        self.ad_limits_by_pair: dict[tuple[str, str], list[AdLimitRule]] = {}
        self.ab_tests_by_id: dict[str, list[ABTestArmRow]] = {}
        self.ab_tests_by_delivery: dict[str, list[ABTestArmRow]] = {}
        self.video_segments_by_delivery: dict[str, list[VideoSegmentMetric]] = {}
        self.source_dates: dict[str, tuple[str, Optional[date]]] = {}

        self._load_all()

    def _load_all(self) -> None:
        self._load_briefs()
        self._load_scopes()
        self._load_ads()
        self._load_deliveries()
        self._load_outcomes()
        self._load_secondary()
        self._load_ad_limits()
        self._load_ab_tests()
        self._load_video_segments()

    def _load_briefs(self) -> None:
        brief_dir = self.dataset_dir / "campaign_briefs"
        for path in sorted(brief_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            match = re.search(r"`(campaign_\d+)`", text)
            if match:
                cid = match.group(1)
                self.briefs[cid] = text
                self.brief_paths[cid] = path

    def _load_scopes(self) -> None:
        with contextlib.closing(_connect_ro(self.dataset_dir / "case_scopes.sqlite")) as conn:
            for row in conn.execute("SELECT * FROM case_scopes"):
                scope = CaseScope(
                    scope_id=row["scope_id"],
                    case_id=row["case_id"],
                    country=row["country"],
                    region=row["region"],
                    audience=row["audience"],
                    platform=row["platform"],
                    channel=row["channel"],
                    device=row["device"],
                    os=row["os"],
                    language=row["language"],
                    age_band=row["age_band"],
                    eligible=row["eligible"],
                    max_spend_usd=parse_decimal(row["max_spend_usd"]),
                )
                self.scopes_by_id[scope.scope_id] = scope
                if scope.case_id:
                    self.scopes_by_case.setdefault(scope.case_id, []).append(scope)

    def _load_ads(self) -> None:
        with contextlib.closing(_connect_ro(self.dataset_dir / "ads.sqlite")) as conn:
            for row in conn.execute("SELECT * FROM ads"):
                ad = AdRecord(
                    ad_id=row["ad_id"],
                    campaign_id=row["campaign_id"],
                    ad_copy=row["ad_copy"] or "",
                    cta=row["cta"] or "",
                    media_path=row["media_path"] or "",
                    ad_source=row["ad_source"],
                    brand=row["brand"],
                )
                self.ads_by_id[ad.ad_id] = ad
                self.ads_by_campaign.setdefault(ad.campaign_id, []).append(ad)

    def _load_deliveries(self) -> None:
        with contextlib.closing(_connect_ro(self.dataset_dir / "delivery_report.sqlite")) as conn:
            for row in conn.execute("SELECT * FROM delivery_report"):
                ddate = parse_date(row["delivery_date"])
                if ddate is None:
                    raise ValueError(
                        f"Missing or invalid delivery_date for delivery {row['delivery_id']}"
                    )
                rec = DeliveryRecord(
                    delivery_id=row["delivery_id"],
                    scope_id=row["scope_id"],
                    delivery_date=ddate,
                    impressions=int(row["impressions"]),
                    clicks=int(row["clicks"]),
                    interactions=int(row["interactions"]) if row["interactions"] is not None else None,
                    video_starts=int(row["video_starts"]) if row["video_starts"] is not None else None,
                    spend_usd=parse_decimal(row["spend_usd"]) or Decimal(0),
                    ad_id=row["ad_id"],
                )
                self.deliveries_by_id[rec.delivery_id] = rec
                self.deliveries_by_scope.setdefault(rec.scope_id, []).append(rec)
                self.deliveries_by_pair.setdefault((rec.scope_id, rec.ad_id), []).append(rec)
                self.deliveries_by_ad.setdefault(rec.ad_id, []).append(rec)
                self.source_dates[rec.delivery_id] = ("delivery", rec.delivery_date)

    def _load_outcomes(self) -> None:
        with contextlib.closing(_connect_ro(self.dataset_dir / "outcome_reports.sqlite")) as conn:
            for row in conn.execute("SELECT * FROM outcome_reports"):
                rdate = parse_date(row["reported_on"])
                if rdate is None:
                    raise ValueError(
                        f"Missing or invalid reported_on for outcome report {row['report_id']}"
                    )
                rec = OutcomeReport(
                    report_id=row["report_id"],
                    delivery_id=row["delivery_id"],
                    event=row["event"],
                    stage=row["stage"],
                    count=int(row["count"]) if row["count"] is not None else None,
                    reported_on=rdate,
                    settles_on=parse_date(row["settles_on"]),
                    measurement_definition=row["measurement_definition"],
                )
                self.outcomes_by_delivery.setdefault(rec.delivery_id, []).append(rec)
                self.source_dates[rec.report_id] = ("outcome_report", rec.reported_on)

    def _load_secondary(self) -> None:
        with contextlib.closing(_connect_ro(self.dataset_dir / "secondary_reports.sqlite")) as conn:
            for row in conn.execute("SELECT * FROM secondary_reports"):
                rdate = parse_date(row["reported_on"])
                if rdate is None:
                    raise ValueError(
                        f"Missing or invalid reported_on for secondary report {row['report_id']}"
                    )
                rec = SecondaryReport(
                    report_id=row["report_id"],
                    delivery_id=row["delivery_id"],
                    metric=row["metric"],
                    numerator=int(row["numerator"]) if row["numerator"] is not None else None,
                    denominator=int(row["denominator"]) if row["denominator"] is not None else None,
                    window_days=int(row["window_days"]),
                    reported_on=rdate,
                    settles_on=parse_date(row["settles_on"]),
                )
                self.secondary_by_delivery.setdefault(rec.delivery_id, []).append(rec)
                self.source_dates[rec.report_id] = ("secondary_report", rec.reported_on)

    def _load_ad_limits(self) -> None:
        with contextlib.closing(_connect_ro(self.dataset_dir / "ad_limits.sqlite")) as conn:
            for row in conn.execute("SELECT * FROM ad_limits"):
                edate = parse_date(row["effective_on"])
                rdate = parse_date(row["reported_on"])
                if edate is None or rdate is None:
                    raise ValueError(
                        f"Missing or invalid effective_on/reported_on for ad limit {row['limit_id']}"
                    )
                rec = AdLimitRule(
                    limit_id=row["limit_id"],
                    scope_id=row["scope_id"],
                    ad_id=row["ad_id"],
                    max_spend_usd=parse_decimal(row["max_spend_usd"]),
                    remaining_capacity=int(row["remaining_capacity"]) if row["remaining_capacity"] is not None else None,
                    effective_on=edate,
                    reported_on=rdate,
                    reason=row["reason"],
                )
                self.ad_limits_by_pair.setdefault((rec.scope_id, rec.ad_id), []).append(rec)
                self.source_dates[rec.limit_id] = ("ad_limit", max(rec.effective_on, rec.reported_on))

    def _load_ab_tests(self) -> None:
        with contextlib.closing(_connect_ro(self.dataset_dir / "ab_tests.sqlite")) as conn:
            for row in conn.execute("SELECT * FROM ab_tests"):
                rdate = parse_date(row["reported_on"])
                if rdate is None:
                    raise ValueError(
                        f"Missing or invalid reported_on for ab_test {row['comparison_id']}"
                    )
                rec = ABTestArmRow(
                    comparison_id=row["comparison_id"],
                    arm_id=row["arm_id"],
                    delivery_id=row["delivery_id"],
                    assignment_method=row["assignment_method"],
                    changed_element=row["changed_element"],
                    held_fixed=row["held_fixed"],
                    reported_on=rdate,
                )
                self.ab_tests_by_id.setdefault(rec.comparison_id, []).append(rec)
                self.ab_tests_by_delivery.setdefault(rec.delivery_id, []).append(rec)
                prev = self.source_dates.get(rec.comparison_id)
                if prev is None or (prev[1] is not None and rec.reported_on > prev[1]):
                    self.source_dates[rec.comparison_id] = ("ab_test", rec.reported_on)

    def _load_video_segments(self) -> None:
        with contextlib.closing(_connect_ro(self.dataset_dir / "video_segment_metrics.sqlite")) as conn:
            for row in conn.execute("SELECT * FROM video_segment_metrics"):
                rdate = parse_date(row["reported_on"])
                if rdate is None:
                    raise ValueError(
                        f"Missing or invalid reported_on for video segment {row['segment_report_id']}"
                    )
                rec = VideoSegmentMetric(
                    segment_report_id=row["segment_report_id"],
                    delivery_id=row["delivery_id"],
                    segment_start_ms=int(row["segment_start_ms"]),
                    segment_end_ms=int(row["segment_end_ms"]),
                    playbacks_at_start=int(row["playbacks_at_start"]),
                    playbacks_at_end=int(row["playbacks_at_end"]),
                    cta_clicks=int(row["cta_clicks"]) if row["cta_clicks"] is not None else None,
                    reported_on=rdate,
                )
                self.video_segments_by_delivery.setdefault(rec.delivery_id, []).append(rec)
                self.source_dates[rec.segment_report_id] = ("video_segment", rec.reported_on)

    def load_requests(self, csv_path: Path) -> list[RequestRecord]:
        required_columns = {
            "case_id",
            "campaign_id",
            "question",
            "as_of",
            "budget_usd",
            "objective",
            "success_event",
            "secondary_metric",
            "secondary_operator",
            "secondary_limit_pct",
        }
        requests: list[RequestRecord] = []
        with open(csv_path, encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = set(reader.fieldnames or [])
            missing_cols = sorted(required_columns - fieldnames)
            if missing_cols:
                raise ValueError(
                    f"Requests CSV {csv_path} missing required columns: {', '.join(missing_cols)}"
                )
            for row_idx, row in enumerate(reader, start=2):
                case_id = (row.get("case_id") or "").strip()
                if not case_id:
                    raise ValueError(f"Missing case_id at row {row_idx} in {csv_path}")
                as_of = parse_date(row.get("as_of"))
                if as_of is None:
                    raise ValueError(f"Missing or invalid as_of for {case_id}")
                budget = parse_decimal(row.get("budget_usd"))
                if budget is None or budget < 0:
                    raise ValueError(f"Missing or invalid budget_usd (< 0) for {case_id}")
                sec_lim = parse_decimal(row.get("secondary_limit_pct"))
                if sec_lim is None:
                    raise ValueError(f"Missing or invalid secondary_limit_pct for {case_id}")
                requests.append(
                    RequestRecord(
                        case_id=case_id,
                        campaign_id=row["campaign_id"],
                        question=row["question"],
                        as_of=as_of,
                        decision_deadline=parse_date(row.get("decision_deadline")),
                        budget_usd=budget,
                        objective=row["objective"],
                        success_event=row["success_event"],
                        outcome_value_usd=parse_decimal(row.get("outcome_value_usd")),
                        incentive_cost_usd=parse_decimal(row.get("incentive_cost_usd")) or Decimal(0),
                        secondary_metric=row["secondary_metric"],
                        secondary_operator=row["secondary_operator"],
                        secondary_limit_pct=sec_lim,
                    )
                )
        return requests
