"""Run the campaign agent and write the required UTF-8 output CSV."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

from agent import AnthropicMessagesClient, CampaignAgent
from loaders import DEFAULT_DATASET_DIR, DatasetStore, find_repo_root


ROOT = find_repo_root()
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
JSON_COLUMNS = {
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
}
OPUS_46_LIST_RATES = (Decimal("5"), Decimal("25"))
PRICE_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"


def _json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def write_output(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=EXPECTED_HEADER, lineterminator="\n", extrasaction="raise"
        )
        writer.writeheader()
        for row in rows:
            serialized = dict(row)
            for key in JSON_COLUMNS:
                serialized[key] = _json_cell(serialized[key])
            writer.writerow(serialized)


def write_trace(path: Path, trace: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _rates(
    model: str, input_rate: str | None, output_rate: str | None
) -> tuple[Decimal | None, Decimal | None, str]:
    input_value = input_rate or os.environ.get("MODEL_INPUT_USD_PER_MILLION")
    output_value = output_rate or os.environ.get("MODEL_OUTPUT_USD_PER_MILLION")
    source = "Explicit run configuration"
    if input_value is not None and output_value is not None:
        return Decimal(input_value), Decimal(output_value), source

    if model.lower().endswith("claude-opus-4-6") or model.lower() == "claude-opus-4-6":
        return OPUS_46_LIST_RATES[0], OPUS_46_LIST_RATES[1], PRICE_SOURCE
    return None, None, "No rate was configured for this model."


def usage_markdown(
    agent: CampaignAgent,
    request_count: int,
    input_rate: Decimal | None,
    output_rate: Decimal | None,
    rate_source: str,
) -> str:
    usage = agent.usage
    total_tokens = usage.input_tokens + usage.output_tokens
    avg_total = total_tokens / request_count if request_count else 0
    avg_input = usage.input_tokens / request_count if request_count else 0
    avg_output = usage.output_tokens / request_count if request_count else 0
    if input_rate is not None and output_rate is not None:
        total_cost = (
            Decimal(usage.input_tokens) * input_rate
            + Decimal(usage.output_tokens) * output_rate
        ) / Decimal(1_000_000)
        avg_cost = total_cost / Decimal(request_count) if request_count else Decimal(0)
        cost_text = f"USD {total_cost:.6f}"
        avg_cost_text = f"USD {avg_cost:.6f}"
        rates = (
            f"Input: USD {input_rate}/million tokens; "
            f"output: USD {output_rate}/million tokens"
        )
    else:
        cost_text = "Unavailable: configure model token rates."
        avg_cost_text = "Unavailable: configure model token rates."
        rates = "No applicable rates configured."

    return "\n".join(
        [
            "# Full-run token usage and cost",
            "",
            "This report is generated only after the run that wrote the submitted CSV.",
            "",
            f"- Requests: {request_count}",
            f"- Provider: {usage.provider}",
            f"- Model: {usage.model}",
            f"- Model calls: {usage.calls}",
            f"- Input tokens: {usage.input_tokens}",
            f"- Output tokens: {usage.output_tokens}",
            f"- Total tokens: {total_tokens}",
            f"- Average input tokens per request: {avg_input:.2f}",
            f"- Average output tokens per request: {avg_output:.2f}",
            f"- Average total tokens per request: {avg_total:.2f}",
            f"- Estimated total cost: {cost_text}",
            f"- Estimated cost per request: {avg_cost_text}",
            f"- Rates used: {rates}",
            f"- Rate source: {rate_source}",
            "",
            "Cost is estimated from actual provider token counts and configured list rates. "
            "Provider discounts, credits, caching, and gateway markups are not included "
            "unless the configured rates account for them.",
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the campaign allocation agent.")
    parser.add_argument(
        "--requests",
        type=Path,
        default=DEFAULT_DATASET_DIR / "marketing_requests.csv",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing campaign briefs, SQLite files, and media.",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output.csv")
    parser.add_argument(
        "--traces",
        type=Path,
        default=ROOT / "challenge-artifacts" / "evaluation" / "traces",
    )
    parser.add_argument(
        "--usage-report",
        type=Path,
        default=ROOT / "challenge-artifacts" / "evaluation" / "usage_report.md",
    )
    parser.add_argument("--model", default=os.environ.get("ANTHROPIC_MODEL"))
    parser.add_argument("--base-url", default=os.environ.get("ANTHROPIC_BASE_URL"))
    parser.add_argument("--input-price-per-million")
    parser.add_argument("--output-price-per-million")
    parser.add_argument("--max-requests", type=int, default=0)
    return parser.parse_args()


def run(args: argparse.Namespace) -> int:
    requests_path = args.requests.resolve()
    dataset_dir = args.dataset.resolve()
    output_path = args.output.resolve()
    trace_dir = args.traces.resolve()
    usage_path = args.usage_report.resolve()

    store = DatasetStore(dataset_dir)
    requests = store.load_requests(requests_path)
    if args.max_requests:
        if args.max_requests < 0:
            raise ValueError("--max-requests must be non-negative")
        requests = requests[: args.max_requests]
    if not requests:
        raise ValueError(f"No requests found in {requests_path}")

    client = AnthropicMessagesClient(model=args.model, base_url=args.base_url)
    agent = CampaignAgent(store, client=client)
    output_rows: list[dict[str, Any]] = []
    try:
        for index, request in enumerate(requests, start=1):
            row, trace = agent.run_case(request)
            output_rows.append(row)
            write_trace(trace_dir / f"{request.case_id}.json", trace)
            print(
                f"[{index}/{len(requests)}] {request.case_id}: "
                f"calls={trace['model']['usage']['calls']} "
                f"input={trace['model']['usage']['input_tokens']} "
                f"output={trace['model']['usage']['output_tokens']}"
            )
    finally:
        client.close()

    write_output(output_path, output_rows)
    input_rate, output_rate, rate_source = _rates(
        agent.usage.model,
        args.input_price_per_million,
        args.output_price_per_million,
    )
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path.write_text(
        usage_markdown(
            agent, len(requests), input_rate, output_rate, rate_source
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"Wrote {len(output_rows)} plans to {output_path}; traces to {trace_dir}; "
        f"usage report to {usage_path}"
    )
    return 0


def main() -> None:
    try:
        raise SystemExit(run(parse_args()))
    except Exception as exc:
        print(f"Agent run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
