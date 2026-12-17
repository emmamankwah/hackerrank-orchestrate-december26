# Campaign Allocation Agent & Evaluator

This solution uses a multimodal LLM/VLM campaign planning agent paired with cutoff-aware deterministic evidence retrieval, exact `Decimal` metric calculation, and independent verification/trace auditing.

## Architecture

1. **Multimodal VLM Creative Inspection (`creative_vision.py`, `media.py`)**:
   - Inspects all unique local creative images and timestamped video storyboard contact sheets (sampling `00:00`, evenly spaced timeline frames, and all recorded `video_segment_metrics` windows) using a vision-capable model (`gpt-6-luna` via `codex exec -i`, or live image blocks via Anthropic Messages).
   - Extracts factual visual summaries, verbatim on-screen text, on-screen language, key visual elements, and chronological timestamped video scenes, cached by file SHA-256 in `challenge-artifacts/creative_vision_cache.json`.
2. **Cutoff-Aware Evidence Tools (`loaders.py`, `evidence.py`, `agent.py`)**:
   - `get_campaign_brief`, `get_case_scopes_and_limits`, `query_performance_at_cutoff`, `query_ab_tests`, `query_video_segments`, `inspect_creative_media`, and `validate_allocation`.
   - Enforces `as_of` cutoffs across deliveries, outcome reports, secondary reports (latest settled + pending state), effective `ad_limits` (`reported_on <= as_of` and `effective_on <= as_of`), in-case A/B tests, video segment metrics, and explicitly referenced external deliveries.
3. **Structured LLM Planning & Self-Repair (`agent.py`, `prompts/system.md`)**:
   - Supports `--backend codex` (default when `ANTHROPIC_API_KEY` is unset, using signed-in `codex exec --output-schema` with `gpt-6-luna`) and `--backend anthropic` (interactive Anthropic Messages tool-calling loop).
   - Evaluates primary objectives (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value` including signed per-ad contribution terms), secondary limits, shared caps, indivisible/zero-capacity limits, visual/copy placement approvals, completed A/B attribution, and proposed test cost/deadline feasibility.
   - Runs `validate_allocation` and schema checks with up to 2 automatic LLM repair attempts per case before finalizing.
4. **Independent Evaluator & Trace Auditor (`evaluation/`)**:
   - `evaluation/independent_review.py` independently recomputes cutoff metrics, allocations, caps, indivisible limits, budget reconciliation, completed A/B arms/cutoffs, and citation grounding directly from `dataset/*.sqlite`.
   - `evaluation/trace_audit.py` audits every per-case trace against `output.csv` (model metadata, token usage, required tool calls, creative inspection grounding, metric agreement, and allocation validation).
   - `evaluation/main.py` writes one `PASS`, `REVIEW`, or `FAIL` verdict per request to `evaluation/evaluation.md` and `evaluation/evaluation.json`.

## Setup

Run from the challenge repository root with Python 3.11+:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code\requirements.txt
```

Ensure either:
- Signed-in `codex` CLI is available on `PATH` (used automatically by `--backend auto` / `--backend codex`), **or**
- `ANTHROPIC_API_KEY` is set in the environment for `--backend anthropic`.

Do not place API keys or credentials in this archive or in submission files.

## Reproduce `output.csv`

From the challenge repository root:

```powershell
.\.venv\Scripts\python.exe code\main.py --workers 8 --resume
```

After extracting `code.zip` into the challenge repository root:

```powershell
.\.venv\Scripts\python.exe main.py --workers 8 --resume
```

This command builds the multimodal creative inspection cache if absent, runs all 500 scored requests in `dataset/marketing_requests.csv`, writes root `output.csv`, saves all 500 traces to `challenge-artifacts/evaluation/traces/`, and writes the combined VLM + planning token report to `challenge-artifacts/evaluation/usage_report.md`.

To run on the 37 worked sample requests during development:

```powershell
.\.venv\Scripts\python.exe code\main.py --requests dataset\sample_marketing_requests.csv --output challenge-artifacts\sample_output.csv --traces challenge-artifacts\sample-traces --usage-report challenge-artifacts\sample_usage_report.md --workers 8 --resume
```

## Evaluate

```powershell
.\.venv\Scripts\python.exe code\evaluation\main.py --requests dataset\marketing_requests.csv --output output.csv --traces challenge-artifacts\evaluation\traces --reference dataset\sample_output.csv
```

After extracting `code.zip` into the challenge repository root:

```powershell
.\.venv\Scripts\python.exe evaluation\main.py --requests dataset\marketing_requests.csv --output output.csv --traces challenge-artifacts\evaluation\traces --reference dataset\sample_output.csv
```

## Comparisons, Reproducibility, and Costs

- **Comparisons**: Completed in-case A/B tests are retrieved from `ab_tests.sqlite` strictly within the case's scopes and `as_of` cutoff; single creative elements are credited only when the test design held other elements fixed. Proposed A/B tests state arms, isolated varied element, held-fixed controls, and primary+secondary decision rules, with `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` included whenever the request supplies pricing or timing.
- **Reproducibility & Nondeterminism**: Retrieval, metric recomputation, and allocation validation are deterministic (`Decimal` arithmetic). LLM planning and VLM visual summaries can exhibit minor phrasing variation across runs. Exact per-call token counts from every model response are logged in per-case traces and aggregated in `evaluation/usage_report.md`.
