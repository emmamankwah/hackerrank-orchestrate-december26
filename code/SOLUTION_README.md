# Campaign allocation agent

This solution uses a tool-calling Claude Messages agent for campaign decisions and deterministic checks for evidence dates, computed metrics, output schema, and allocations. The tools read the supplied CSV, campaign briefs, SQLite reports, and local creative media. Image files are sent to the model as images; video files are sampled into timestamped frames and attached with relevant video-segment evidence.

## Setup

Run from the challenge repository root with Python 3.11 or later:

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r code\requirements.txt

Set ANTHROPIC_API_KEY for an Anthropic Messages endpoint, or set ANTHROPIC_AUTH_TOKEN, ANTHROPIC_BASE_URL, and ANTHROPIC_MODEL for an Anthropic-compatible gateway. Do not place credentials in this archive or in the submission files.

## Generate output

From the challenge repository root:

    .\.venv\Scripts\python.exe code\main.py

After extracting code.zip into the challenge repository root, the equivalent command is:

    .\.venv\Scripts\python.exe main.py

The run reads dataset/marketing_requests.csv, writes one plan per request to root output.csv, stores one trace per case under challenge-artifacts/evaluation/traces/, and writes the usage report under challenge-artifacts/evaluation/usage_report.md. A failed model call stops the run before it writes a partial output CSV.

Use the sample request file while developing:

    .\.venv\Scripts\python.exe code\main.py --requests dataset\sample_marketing_requests.csv --output challenge-artifacts\sample_output.csv --traces challenge-artifacts\sample-traces

## Evaluate

After a run, evaluate the scored output and traces:

    .\.venv\Scripts\python.exe code\evaluation\main.py --requests dataset\marketing_requests.csv --output output.csv --traces challenge-artifacts\evaluation\traces --reference dataset\sample_output.csv

After extracting code.zip into the challenge repository root, use:

    .\.venv\Scripts\python.exe evaluation\main.py --requests dataset\marketing_requests.csv --output output.csv --traces challenge-artifacts\evaluation\traces --reference dataset\sample_output.csv

The evaluator runs independent_review.py, which independently recomputes metrics and checks eligibility, limits, budgets, comparisons, and citations from the raw challenge files. trace_audit.py separately checks model metadata, retrieval coverage, trace-to-output consistency, and allocation validation. evaluation/main.py writes one PASS, REVIEW, or FAIL verdict per request.

The worked sample plans guide evaluator development but are not treated as exact-output targets. Allocation choices remain model decisions; code recomputes metric fields and rejects unsupported or over-limit allocations. Model calls and creative interpretation can vary between runs. Token counts come from the actual provider responses; cost is estimated from the configured token rates. The default rate for Claude Opus 4.6 follows Anthropic's published list price and does not include gateway markups, credits, caching discounts, or negotiated rates.

## Submission package

The submission staging process copies the runnable files from code/ into a clean archive root, then adds the generated evaluation/evaluation.md, evaluation/usage_report.md, and scored traces. The dataset and credentials are excluded.
