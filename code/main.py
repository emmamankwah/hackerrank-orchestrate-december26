"""Run the campaign agent and write the required UTF-8 output CSV, traces, and usage report."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import sys
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from agent import AnthropicMessagesClient, CampaignAgent, CodexExecClient
from creative_vision import DEFAULT_CACHE_PATH, build_vision_cache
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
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
    return (
        None,
        None,
        "No public per-token list price is published for this signed-in Codex subscription model (configure --input-price-per-million / --output-price-per-million to estimate USD cost).",
    )


def _load_vision_usage(cache_path: Path) -> dict[str, Any] | None:
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        usage = data.get("usage") or {}
        if int(usage.get("calls", 0)) > 0:
            return {
                "provider": data.get("provider", "codex-cli"),
                "model": data.get("model", "gpt-6-luna"),
                "calls": int(usage.get("calls", 0)),
                "input_tokens": int(usage.get("input_tokens", 0)),
                "cached_input_tokens": int(usage.get("cached_input_tokens", 0)),
                "output_tokens": int(usage.get("output_tokens", 0)),
            }
    except Exception:
        return None
    return None


def usage_markdown(
    *,
    provider: str,
    model: str,
    planning_calls: int,
    planning_in: int,
    planning_cached: int,
    planning_out: int,
    vision_usage: dict[str, Any] | None,
    request_count: int,
    input_rate: Decimal | None,
    output_rate: Decimal | None,
    rate_source: str,
) -> str:
    v_calls = vision_usage["calls"] if vision_usage else 0
    v_in = vision_usage["input_tokens"] if vision_usage else 0
    v_cached = vision_usage["cached_input_tokens"] if vision_usage else 0
    v_out = vision_usage["output_tokens"] if vision_usage else 0

    total_calls = planning_calls + v_calls
    total_in = planning_in + v_in
    total_cached = planning_cached + v_cached
    total_out = planning_out + v_out
    total_tokens = total_in + total_out

    avg_in = total_in / request_count if request_count else 0.0
    avg_out = total_out / request_count if request_count else 0.0
    avg_total = total_tokens / request_count if request_count else 0.0

    if input_rate is not None and output_rate is not None:
        total_cost = (
            Decimal(total_in) * input_rate + Decimal(total_out) * output_rate
        ) / Decimal(1_000_000)
        avg_cost = total_cost / Decimal(request_count) if request_count else Decimal(0)
        cost_text = f"USD {total_cost:.6f}"
        avg_cost_text = f"USD {avg_cost:.6f}"
        rates = (
            f"Input: USD {input_rate}/million tokens; "
            f"output: USD {output_rate}/million tokens"
        )
    else:
        cost_text = "USD 0.000000 incremental API fee (covered by signed-in Codex subscription; no public per-token list price configured)"
        avg_cost_text = "USD 0.000000 incremental API fee (see rate source)"
        rates = "No per-token USD rate configured."

    lines = [
        "# Full-run token usage and cost",
        "",
        "This report covers the complete run that produced the submitted `output.csv`, "
        "including both multimodal creative VLM inspection and per-case campaign planning.",
        "",
        "## Overall Totals",
        "",
        f"- Requests: {request_count}",
        f"- Provider: {provider}",
        f"- Model: {model}",
        f"- Total model calls: {total_calls}",
        f"- Total input tokens: {total_in:,} (cached input tokens: {total_cached:,})",
        f"- Total output tokens: {total_out:,}",
        f"- Total tokens: {total_tokens:,}",
        f"- Average input tokens per request: {avg_in:,.2f}",
        f"- Average output tokens per request: {avg_out:,.2f}",
        f"- Average total tokens per request: {avg_total:,.2f}",
        f"- Estimated total cost: {cost_text}",
        f"- Estimated cost per request: {avg_cost_text}",
        f"- Rates used: {rates}",
        f"- Rate source: {rate_source}",
        "",
        "## Stage / Component Breakdown",
        "",
        "| Stage | Provider | Model | Calls | Input Tokens | Cached Input Tokens | Output Tokens | Total Tokens |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if vision_usage:
        lines.append(
            f"| Multimodal creative VLM inspection (88 unique local assets) | {vision_usage['provider']} | "
            f"{vision_usage['model']} | {v_calls:,} | {v_in:,} | {v_cached:,} | {v_out:,} | {v_in + v_out:,} |"
        )
    lines.append(
        f"| Per-case campaign planning ({request_count} requests) | {provider} | {model} | "
        f"{planning_calls:,} | {planning_in:,} | {planning_cached:,} | {planning_out:,} | {planning_in + planning_out:,} |"
    )
    lines.append(
        f"| **Total** | **{provider}** | **{model}** | **{total_calls:,}** | **{total_in:,}** | "
        f"**{total_cached:,}** | **{total_out:,}** | **{total_tokens:,}** |"
    )
    lines.extend(
        [
            "",
            "Token counts are summed directly from actual provider `turn.completed` / response usage fields across every trace and creative inspection record.",
            "",
        ]
    )
    return "\n".join(lines)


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
    parser.add_argument(
        "--backend",
        choices=("auto", "codex", "anthropic"),
        default="auto",
        help="Model backend: auto uses Anthropic if ANTHROPIC_API_KEY is set, else Codex CLI.",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=os.environ.get("ANTHROPIC_BASE_URL"))
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high"),
        default="medium",
        help="Reasoning effort for Codex CLI backend.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel worker threads for case execution.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed per-case checkpoints if present.",
    )
    parser.add_argument(
        "--vision-cache",
        type=Path,
        default=DEFAULT_CACHE_PATH,
    )
    parser.add_argument("--input-price-per-million")
    parser.add_argument("--output-price-per-million")
    parser.add_argument("--max-requests", type=int, default=0)
    return parser.parse_args()


def _select_client(args: argparse.Namespace) -> AnthropicMessagesClient | CodexExecClient:
    backend = args.backend
    if backend == "auto":
        backend = "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "codex"
    if backend == "anthropic":
        return AnthropicMessagesClient(
            model=args.model or os.environ.get("ANTHROPIC_MODEL"),
            base_url=args.base_url,
        )
    return CodexExecClient(
        model=args.model,
        reasoning_effort=args.reasoning_effort,
    )


def run(args: argparse.Namespace) -> int:
    requests_path = args.requests.resolve()
    dataset_dir = args.dataset.resolve()
    output_path = args.output.resolve()
    trace_dir = args.traces.resolve()
    usage_path = args.usage_report.resolve()
    checkpoint_dir = trace_dir.parent / (trace_dir.name + "-rows")

    store = DatasetStore(dataset_dir)
    requests = store.load_requests(requests_path)
    if args.max_requests:
        if args.max_requests < 0:
            raise ValueError("--max-requests must be non-negative")
        requests = requests[: args.max_requests]
    if not requests:
        raise ValueError(f"No requests found in {requests_path}")

    client = _select_client(args)
    if isinstance(client, CodexExecClient) and not args.vision_cache.is_file():
        print("Building multimodal VLM creative inspection cache...", flush=True)
        build_vision_cache(
            dataset_dir=dataset_dir,
            cache_path=args.vision_cache.resolve(),
            workers=max(1, args.workers),
            model=args.model,
        )

    agent = CampaignAgent(store, client=client)
    rows_by_case: dict[str, dict[str, Any]] = {}
    traces_by_case: dict[str, dict[str, Any]] = {}
    pending_requests = []

    if args.resume:
        for req in requests:
            row_file = checkpoint_dir / f"{req.case_id}.json"
            trace_file = trace_dir / f"{req.case_id}.json"
            if row_file.is_file() and trace_file.is_file():
                try:
                    rows_by_case[req.case_id] = json.loads(row_file.read_text(encoding="utf-8"))
                    traces_by_case[req.case_id] = json.loads(trace_file.read_text(encoding="utf-8"))
                    continue
                except json.JSONDecodeError:
                    pass
            pending_requests.append(req)
        print(
            f"Resume enabled: {len(rows_by_case)} cached cases, {len(pending_requests)} remaining.",
            flush=True,
        )
    else:
        pending_requests = list(requests)

    lock = threading.Lock()
    completed = len(rows_by_case)
    total = len(requests)
    t_start = time.time()
    errors: list[tuple[str, str]] = []

    def _run_one(req: Any) -> tuple[str, dict[str, Any], dict[str, Any]]:
        row, trace = agent.run_case(req)
        write_json(trace_dir / f"{req.case_id}.json", trace)
        write_json(checkpoint_dir / f"{req.case_id}.json", row)
        return req.case_id, row, trace

    try:
        workers = max(1, args.workers if isinstance(client, CodexExecClient) else min(args.workers, 4))
        if workers == 1:
            for req in pending_requests:
                cid, row, trace = _run_one(req)
                rows_by_case[cid] = row
                traces_by_case[cid] = trace
                completed += 1
                u = trace["model"]["usage"]
                print(
                    f"[{completed}/{total}] {cid}: calls={u['calls']} "
                    f"in={u['input_tokens']} out={u['output_tokens']} "
                    f"allocs={len(row['allocations_json'])} unalloc={row['unallocated_budget_usd']}",
                    flush=True,
                )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {ex.submit(_run_one, req): req for req in pending_requests}
                for fut in concurrent.futures.as_completed(fut_map):
                    req = fut_map[fut]
                    try:
                        cid, row, trace = fut.result()
                        with lock:
                            rows_by_case[cid] = row
                            traces_by_case[cid] = trace
                            completed += 1
                            u = trace["model"]["usage"]
                            elapsed = time.time() - t_start
                            print(
                                f"[{completed}/{total}] {cid}: calls={u['calls']} "
                                f"in={u['input_tokens']} out={u['output_tokens']} "
                                f"allocs={len(row['allocations_json'])} unalloc={row['unallocated_budget_usd']} "
                                f"({elapsed:.0f}s)",
                                flush=True,
                            )
                    except Exception as exc:
                        with lock:
                            errors.append((req.case_id, f"{type(exc).__name__}: {exc}"))
                            print(
                                f"[ERR] {req.case_id}: {type(exc).__name__}: {exc}",
                                file=sys.stderr,
                                flush=True,
                            )
    finally:
        client.close()

    if errors:
        raise RuntimeError(
            f"{len(errors)} cases failed (re-run with --resume to finish): {errors[:5]}"
        )

    output_rows = [rows_by_case[req.case_id] for req in requests]
    write_output(output_path, output_rows)

    # Sum exact usage across ALL traces in this run (including resumed cases!)
    plan_calls = sum(int(traces_by_case[r.case_id]["model"]["usage"]["calls"]) for r in requests)
    plan_in = sum(int(traces_by_case[r.case_id]["model"]["usage"]["input_tokens"]) for r in requests)
    plan_cached = sum(int(traces_by_case[r.case_id]["model"]["usage"].get("cached_input_tokens", 0)) for r in requests)
    plan_out = sum(int(traces_by_case[r.case_id]["model"]["usage"]["output_tokens"]) for r in requests)
    first_model = traces_by_case[requests[0].case_id]["model"]
    provider = str(first_model.get("provider", client.provider))
    model_name = str(first_model.get("name", client.model))

    vision_usage = _load_vision_usage(args.vision_cache.resolve()) if isinstance(client, CodexExecClient) else None
    input_rate, output_rate, rate_source = _rates(
        model_name,
        args.input_price_per_million,
        args.output_price_per_million,
    )
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path.write_text(
        usage_markdown(
            provider=provider,
            model=model_name,
            planning_calls=plan_calls,
            planning_in=plan_in,
            planning_cached=plan_cached,
            planning_out=plan_out,
            vision_usage=vision_usage,
            request_count=len(requests),
            input_rate=input_rate,
            output_rate=output_rate,
            rate_source=rate_source,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"Wrote {len(output_rows)} plans to {output_path}; traces to {trace_dir}; "
        f"usage report to {usage_path}",
        flush=True,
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
