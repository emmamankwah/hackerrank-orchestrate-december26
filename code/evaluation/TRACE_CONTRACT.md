# Per-case trace contract (review gate)

Every scored and sample case run must emit `code/evaluation/traces/<case_id>.json`.
The independent auditor (`code/evaluation/trace_audit.py`) fails a case when its
trace is missing or disagrees with the submitted `output.csv`.

## Required shape

```json
{
  "trace_version": 1,
  "case_id": "case_36",
  "as_of": "2026-12-16",
  "generated_at": "2026-12-13T11:00:00Z",
  "model": {
    "provider": "anthropic",
    "name": "<model id>",
    "temperature": 0,
    "prompt_hash": "<sha256 of system+user prompt>",
    "usage": {"calls": 2, "input_tokens": 4200, "output_tokens": 900}
  },
  "cache_key": "<hash of inputs/prompts/media>",
  "tool_calls": [
    {
      "name": "query_performance_at_cutoff",
      "args": {"scope_id": "scope_110", "ad_ids": ["ad_12", "ad_13"]},
      "result_summary": "2 deliveries <= as_of",
      "source_ids": ["delivery_01", "delivery_02"]
    }
  ],
  "retrieved_source_ids": ["case_36", "scope_110", "delivery_01"],
  "metrics": [
    {
      "ad_id": "ad_12",
      "scope_id": "scope_110",
      "primary": {"name": "cost_per_outcome", "value": 9.0, "status": "confirmed"},
      "secondary": {"name": "late_gift_fulfillment_rate", "value": 4.0, "status": "confirmed"}
    }
  ],
  "candidates": [
    {"ad_id": "ad_12", "scope_id": "scope_110", "cap_usd": 55, "indivisible": false}
  ],
  "allocation_validation": {"passed": true, "errors": []},
  "final": {
    "allocations": [
      {"ad_variant_id": "ad_12", "scope_id": "scope_110", "allocation_usd": 55}
    ],
    "unallocated_budget_usd": 70
  }
}
```

## Auditor rules (all FAIL unless noted)

1. One trace file per submitted `case_id`; `case_id`, `as_of` match the request.
2. `model.provider`, `model.name`, `model.temperature`, `model.prompt_hash` present;
   `usage.calls >= 1` and token counts are integers >= 0.
3. `tool_calls` is non-empty; every call has `name`, `args`, `source_ids`.
   Unknown tool names are WARN.
4. Every `source_id` cited in the output row's `evidence_refs_json` appears in
   `retrieved_source_ids` (grounding: no claim without retrieval).
5. Every funded output allocation appears in `final.allocations` with the same
   amount (tolerance $0.01) and vice versa; `unallocated_budget_usd` matches.
6. Every output `decision_metrics_json` entry has a matching trace metric
   (ad, scope) whose primary/secondary values agree (null must match null).
7. If the output funds anything, `allocation_validation.passed` is true and
   `errors` is empty.
8. `cache_key` present (WARN if absent) so the run is replayable.
