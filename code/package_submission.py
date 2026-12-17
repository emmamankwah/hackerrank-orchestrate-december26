"""Create and inspect a clean code.zip from source and actual run artifacts."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


def _raise_csv_field_size_limit() -> None:
    limit = min(sys.maxsize, 2**31 - 1)
    while limit >= 1024 * 1024:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


_raise_csv_field_size_limit()


def find_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here.parent, *here.parents]:
        if (candidate / "dataset" / "marketing_requests.csv").is_file():
            return candidate
    raise RuntimeError("Could not locate dataset/marketing_requests.csv")


ROOT = find_root()
SOURCE = ROOT / "code"
ARTIFACTS = ROOT / "challenge-artifacts"
STAGE = ROOT / "submission-stage"
ARCHIVE = ROOT / "code.zip"

SKIP_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "node_modules",
    ".git",
    "traces",
}
SKIP_FILES = {
    ".env",
    ".env.local",
    "evaluation.md",
    "usage_report.md",
    "offline_generate.py",
}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".key", ".pem"}
ARCHIVE_FORBIDDEN_PARTS = SKIP_NAMES - {"traces"}


def _is_forbidden_filename(name: str) -> bool:
    lower = name.lower()
    if name in SKIP_FILES:
        return True
    if lower == ".env" or lower.startswith(".env.") or ".env" in lower:
        return True
    if Path(name).suffix.lower() in FORBIDDEN_SUFFIXES:
        return True
    return False


def _is_zip_slip_path(member_name: str) -> bool:
    if not member_name or member_name.startswith(("/", "\\")):
        return True
    if "\\" in member_name:
        return True
    pure = PurePosixPath(member_name)
    if pure.is_absolute() or ".." in pure.parts:
        return True
    if pure.parts and ":" in pure.parts[0]:
        return True
    return False


def copy_source() -> None:
    if STAGE.exists():
        raise FileExistsError(
            f"{STAGE} already exists; inspect or move it aside before packaging."
        )
    STAGE.mkdir(parents=True)
    readme = SOURCE / "SOLUTION_README.md"
    shutil.copy2(readme, STAGE / "README.md")
    for path in sorted(SOURCE.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(SOURCE)
        if any(part in SKIP_NAMES for part in relative.parts):
            continue
        if _is_forbidden_filename(path.name):
            continue
        if path == readme:
            continue
        target = STAGE / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def add_run_artifacts() -> None:
    evaluation = ARTIFACTS / "evaluation"
    required = [
        evaluation / "evaluation.md",
        evaluation / "usage_report.md",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Full-run artifacts are missing: " + ", ".join(missing)
        )
    target_evaluation = STAGE / "evaluation"
    target_evaluation.mkdir(parents=True, exist_ok=True)
    for path in required:
        shutil.copy2(path, target_evaluation / path.name)

    traces = evaluation / "traces"
    if not traces.is_dir():
        raise FileNotFoundError(f"Scored traces are missing: {traces}")
    trace_files = sorted(traces.glob("*.json"))
    if not trace_files:
        raise FileNotFoundError(f"No case traces found in {traces}")
    target_traces = target_evaluation / "traces"
    target_traces.mkdir(parents=True, exist_ok=True)
    for path in trace_files:
        shutil.copy2(path, target_traces / path.name)


def check_output_coverage() -> None:
    requests_path = ROOT / "dataset" / "marketing_requests.csv"
    output_path = ROOT / "output.csv"
    if not output_path.is_file():
        raise FileNotFoundError(f"Generated output is missing: {output_path}")
    with requests_path.open(encoding="utf-8-sig", newline="") as fh:
        request_ids = [row["case_id"] for row in csv.DictReader(fh)]
    with output_path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        output_ids = [row["case_id"] for row in reader]
        header = reader.fieldnames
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
    if header != expected_header:
        raise ValueError(f"output.csv header mismatch: {header}")
    if output_ids != request_ids:
        raise ValueError(
            f"output.csv case coverage/order mismatch: "
            f"{len(output_ids)} output rows vs {len(request_ids)} requests"
        )
    evaluation_dir = ARTIFACTS / "evaluation"
    evaluation_json = evaluation_dir / "evaluation.json"
    evaluation_md = evaluation_dir / "evaluation.md"
    usage_report = evaluation_dir / "usage_report.md"
    if not evaluation_json.is_file() or not evaluation_md.is_file():
        raise FileNotFoundError("Full-run evaluation report is missing.")
    if not usage_report.is_file():
        raise FileNotFoundError("Full-run usage report is missing.")
    report = json.loads(evaluation_json.read_text(encoding="utf-8"))
    summary = report.get("summary", {})
    if summary.get("requested_cases") != len(request_ids):
        raise ValueError("Evaluation report does not cover the scored request file.")
    if len(report.get("verdicts", [])) != len(request_ids):
        raise ValueError("Evaluation report must contain one verdict per scored case.")
    if summary.get("fail", 1) != 0:
        raise ValueError("Evaluation report contains failing case verdicts.")
    trace_dir = evaluation_dir / "traces"
    trace_ids = {path.stem for path in trace_dir.glob("*.json")} if trace_dir.is_dir() else set()
    if trace_ids != set(request_ids):
        raise ValueError(
            f"Scored trace coverage mismatch: {len(trace_ids)} traces for "
            f"{len(request_ids)} requests."
        )


def make_archive() -> None:
    if ARCHIVE.exists():
        raise FileExistsError(
            f"{ARCHIVE} already exists; move the previous archive aside first."
        )
    with zipfile.ZipFile(
        ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=8
    ) as archive:
        for path in sorted(STAGE.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(STAGE).as_posix())


def verify_archive() -> list[str]:
    with zipfile.ZipFile(ARCHIVE, "r") as archive:
        names = archive.namelist()
        required = {
            "README.md",
            "requirements.txt",
            "main.py",
            "agent.py",
            "evaluation/main.py",
            "evaluation/independent_review.py",
            "evaluation/trace_audit.py",
            "evaluation/evaluation.md",
            "evaluation/usage_report.md",
        }
        zip_slip = [name for name in names if _is_zip_slip_path(name)]
        if zip_slip:
            raise ValueError("Archive contains unsafe zip-slip paths: " + ", ".join(zip_slip))
        forbidden = []
        for name in names:
            pure = PurePosixPath(name)
            fname = pure.name.lower()
            if (
                name.startswith("dataset/")
                or fname == ".env"
                or fname.startswith(".env.")
                or ".env" in fname
                or fname == "offline_generate.py"
                or pure.suffix.lower() == ".zip"
                or pure.suffix.lower() in FORBIDDEN_SUFFIXES
                or any(part in ARCHIVE_FORBIDDEN_PARTS for part in pure.parts)
            ):
                forbidden.append(name)
        if forbidden:
            raise ValueError("Archive contains excluded files: " + ", ".join(forbidden))
        missing = sorted(required - set(names))
        if missing:
            raise ValueError("Archive missing required files: " + ", ".join(missing))
        has_trace = any(
            name.startswith("evaluation/traces/") and name.endswith(".json")
            for name in names
        )
        if not has_trace:
            raise ValueError("Archive missing scored traces under evaluation/traces/*.json")
        with tempfile.TemporaryDirectory(prefix="code-zip-check-") as temp:
            archive.extractall(temp)
            extracted = Path(temp)
            for item in ("README.md", "main.py", "requirements.txt", "evaluation/evaluation.md"):
                if not (extracted / item).is_file():
                    raise ValueError(f"Archive extraction check failed for {item}")
        return names


def main() -> int:
    check_output_coverage()
    stage_created = False
    try:
        copy_source()
        stage_created = True
        add_run_artifacts()
        make_archive()
        names = verify_archive()
    except Exception:
        if stage_created and STAGE.exists():
            shutil.rmtree(STAGE, ignore_errors=True)
        raise
    print(f"Created {ARCHIVE} with {len(names)} files.")
    for name in names:
        print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
