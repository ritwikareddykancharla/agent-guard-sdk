# agent-guard-sdk

Every team building LLM agents ends up rewriting the same boilerplate: PII scrubbing before prompts, JSON output retries, loop limits, token-cost tracking, and turning production failures into eval cases.

`agent-guard-sdk` packages those four primitives into a single `pip`-installable Python decorator (`@guard.trace_and_validate`) and a Typer CLI (`agent-guard`) with zero framework lock-in.

[![CI — Pytest, CLI & Benchmark Gate](https://github.com/ritwikareddykancharla/agent-guard-sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/ritwikareddykancharla/agent-guard-sdk/actions/workflows/ci.yml)

**Live Interactive Showcase & Profiler (AWS CloudFront + S3 OAC + Lambda):** https://dq4vtfvci1kdt.cloudfront.net/

---

## What It Does

- **Input/output validation guardrails:** Deterministic local redaction for emails, SSNs, phone numbers, Luhn-checked credit cards, AWS access keys, OpenAI/Anthropic/Stripe keys, and JWTs before upstream LLM calls. Scans untrusted tool outputs for prompt injections and retries invalid Pydantic v2 outputs up to `max_retries=2`. Measured at **50/50 (100%)** leak catch rate with **0/15 (0%)** false positives.
- **Per-step token & latency profiler:** Wraps any sync or async Python function, records step latency, TTFT, input/output tokens, USD cost, and guardrail overhead in microseconds, emits OpenTelemetry-compatible JSON spans to `traces.jsonl`, and flags the slowest and costliest node. Measured at **0.028 ms p50 / 0.044 ms p95** per-step overhead across 400 steps.
- **Loop & spend circuit breakers:** Enforces hard `max_steps`, `max_usd`, and identical-tool-loop caps per trace session, raising typed `AgentBudgetExceeded` before runaway retries burn spend. Measured at **25/25 (100%)** runaway cases halted with **$0.000000** over-cap spend.
- **Trace-to-eval CLI:** `agent-guard report <traces.jsonl>` prints a per-step p50/p95 waterfall and bottleneck breakdown; `agent-guard export-evals <traces.jsonl> --out eval_cases.jsonl` turns blocked, budget-halted, and redacted production runs into a Pytest JSONL regression dataset.

---

## Verified Benchmark Results

All numbers below come directly from [`benchmarks/run_benchmark.py`](benchmarks/run_benchmark.py) and are saved verbatim in [`benchmarks/results.json`](benchmarks/results.json).

| Benchmark Suite | Scope | Measured Result |
|---|---|---|
| **Local Guardrail + Profiler Overhead** | 100 multi-step runs (400 decorated steps) | **0.028 ms p50** / **0.044 ms p95** per step (**0.177 ms p95** per 4-step run) |
| **PII & Secret Redaction** | 50 synthetic leaks + 15 benign controls | **50/50 (100.0%)** caught before upstream call · **0/15 (0.0%)** false positives |
| **Runaway Loop & Spend Breakers** | 9 `max_steps`, 8 identical loops, 8 `max_usd` | **25/25 (100.0%)** halted cleanly · **$0.000000** over-cap spend |
| **Live AWS Bedrock Multi-Step Traces** | 15 traces (44 OTel spans) on Amazon Nova Lite & Claude Haiku 4.5 | **10/10** clean Pydantic runs · **14** PII/secrets scrubbed · **3/3** tool injections blocked · **2/2** loops halted · **$0.004609** total spend · **15** eval cases exported |

### Real CLI Output (`agent-guard report benchmarks/live_traces.jsonl --plain`)

```text
AGENT-GUARD PROFILER REPORT
======================================================================================
Traces: 15  |  Spans: 44  |  Total Latency: 242547.9 ms  |  Tokens: 2,664  |  Spend: $0.004609
Guardrail Overhead p50/p95: 0.173 / 1.376 ms  |  PII Redactions: 14  |  Blocks: 3  |  Budget Halts: 2
--------------------------------------------------------------------------------------
STEP                     CALLS  P50(ms)  P95(ms)   TOK%   USD% FLAMEGRAPH (LATENCY SHARE)
--------------------------------------------------------------------------------------
synthesize_triage_plan      10  15571.7  76404.9  70.3%  97.9% ###################  95.8% [BOTTLENECK: TIME+USD]
classify_ticket             15    602.0   1382.7  29.7%   2.1% #                     4.2%
fetch_crm_note              19      0.1      0.2   0.0%   0.0% #                     0.0%
======================================================================================
```

`agent-guard report` immediately isolates `synthesize_triage_plan` as the single node driving **95.8%** of latency and **97.9%** of USD spend, while `classify_ticket` on Amazon Nova Lite accounts for **2.1%** of spend at `602.0 ms` p50 and `fetch_crm_note` blocks all 3 injected tool payloads in `0.1 ms` before Claude Haiku 4.5 is ever called.

---

## Architecture Diagrams

### System Architecture
![System Architecture](docs/architecture.svg)

### Execution Lifecycle & Short-Circuit Sequence
![Execution Sequence](docs/sequence_diagram.svg)

---

## Quickstart

### 1. Install the SDK & CLI
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
```

### 2. Wrap Any Sync or Async Agent Function
```python
from pydantic import BaseModel
from agent_guard import AgentGuard, AgentBudgetExceeded

class TriagePlan(BaseModel):
    severity: str
    owner_team: str
    action: str

guard = AgentGuard(
    max_steps=8,
    max_usd=0.05,
    redact_pii=True,
    check_injection=True,
    trace_path="traces.jsonl",
)

@guard.trace_and_validate(model="us.amazon.nova-lite-v1:0", output_model=TriagePlan, max_retries=2)
def triage(prompt: str, validation_error: str | None = None) -> dict:
    return invoke_model(prompt, validation_error=validation_error)

with guard.session():
    try:
        plan = triage("Refund for jane@acme.io on card 4532 0151 1283 0366")
    except AgentBudgetExceeded as exc:
        print(exc.reason, exc.spent_usd, exc.cap_usd)
```

### 3. Profile Traces & Export Pytest Regression Evals
```bash
agent-guard report benchmarks/live_traces.jsonl
agent-guard export-evals benchmarks/live_traces.jsonl --out benchmarks/eval_cases.jsonl
agent-guard scan "Email ops@acme.io with key AKIAIOSFODNN7EXAMPLE" --json
```

### 4. Run Tests, Local Web Console, or Live Bedrock Benchmark
```bash
.venv/bin/pytest -v
.venv/bin/python benchmarks/run_benchmark.py --check-gate
.venv/bin/uvicorn backend.app.main:app --reload --port 8080

# Re-run 15 live AWS Bedrock traces in us-west-2
eval "$(aws configure export-credentials --profile portfolio --format env)"
export AWS_REGION=us-west-2
.venv/bin/python benchmarks/run_benchmark.py --live
```

### 5. Deploy Serverless Showcase (AWS S3 OAC + CloudFront + Lambda)
```bash
bash scripts/deploy_cloudfront.sh
```
