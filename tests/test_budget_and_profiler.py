"""Offline tests for Primitives 2 & 3: Per-step profiler, OTel spans, and budget/loop breakers."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from agent_guard import (
    AgentBudgetExceeded,
    AgentGuard,
    load_spans,
    summarize_traces,
)


def test_max_steps_circuit_breaker_halts_cleanly() -> None:
    guard = AgentGuard(max_steps=3, max_usd=0.50, max_identical_calls=0, emit_otel_sdk=False)

    @guard.trace_and_validate(name="step_worker", model="us.amazon.nova-lite-v1:0")
    def step_worker(idx: int) -> dict:
        return {"text": f"step {idx}", "usage": {"inputTokens": 50, "outputTokens": 20}}

    with guard.session() as tracker:
        for i in range(3):
            step_worker(i)
        with pytest.raises(AgentBudgetExceeded) as exc_info:
            step_worker(3)

    exc = exc_info.value
    assert exc.reason == "max_steps_exceeded"
    assert exc.steps_taken == 3
    assert exc.spent_usd <= exc.cap_usd
    assert tracker.steps_taken == 3
    assert guard.profiler.spans[-1].status == "BUDGET_EXCEEDED"


def test_max_usd_circuit_breaker_enforces_spend_cap() -> None:
    guard = AgentGuard(max_steps=20, max_usd=0.003, max_identical_calls=0, emit_otel_sdk=False)

    @guard.trace_and_validate(name="expensive_call", model="us.anthropic.claude-haiku-4-5-20251001-v1:0")
    def expensive_call(idx: int) -> dict:
        # 500 input ($0.0005) + 400 output ($0.0020) = $0.0025 per call
        return {"text": f"out {idx}", "usage": {"inputTokens": 500, "outputTokens": 400}}

    with guard.session():
        expensive_call(1)  # $0.0025 <= $0.003 -> OK
        with pytest.raises(AgentBudgetExceeded) as exc_info:
            expensive_call(2)  # $0.0050 > $0.003 -> halted

    assert exc_info.value.reason == "max_usd_exceeded"
    assert exc_info.value.cap_usd == 0.003


def test_identical_tool_loop_breaker_catches_infinite_retries() -> None:
    guard = AgentGuard(max_steps=10, max_usd=0.50, max_identical_calls=3, emit_otel_sdk=False)

    @guard.trace_and_validate(name="query_db", kind="tool", model="tool-db")
    def query_db(sql: str) -> str:
        return "empty"

    with guard.session():
        query_db("SELECT * FROM missing_table")
        query_db("SELECT * FROM missing_table")
        query_db("SELECT * FROM missing_table")
        with pytest.raises(AgentBudgetExceeded) as exc_info:
            query_db("SELECT * FROM missing_table")

    assert exc_info.value.reason == "identical_tool_loop_detected"
    assert exc_info.value.steps_taken == 3


@pytest.mark.asyncio
async def test_async_decorator_profiles_and_scrubs(tmp_path: Path) -> None:
    trace_file = tmp_path / "async_traces.jsonl"
    guard = AgentGuard(trace_path=trace_file, emit_otel_sdk=False)

    @guard.trace_and_validate(name="async_planner", model="us.amazon.nova-lite-v1:0")
    async def async_planner(prompt: str) -> dict:
        await asyncio.sleep(0.005)
        return {"text": prompt, "usage": {"inputTokens": 80, "outputTokens": 40}, "ttft_ms": 4.2}

    with guard.session(trace_id="trace-async-001"):
        res = await async_planner("Contact ops@acme.dev for approval")

    assert "[REDACTED_EMAIL]" in res["text"]
    spans = load_spans(trace_file)
    assert len(spans) == 1
    assert spans[0].trace_id == "trace-async-001"
    assert spans[0].ttft_ms == 4.2
    assert spans[0].duration_ms >= 4.0
    assert spans[0].attributes["gen_ai.usage.input_tokens"] == 80


def test_profiler_flags_latency_and_cost_bottlenecks(tmp_path: Path) -> None:
    trace_file = tmp_path / "bottleneck.jsonl"
    guard = AgentGuard(trace_path=trace_file, emit_otel_sdk=False)

    @guard.trace_and_validate(name="fast_classify", model="us.amazon.nova-lite-v1:0")
    def fast_classify(x: str) -> dict:
        return {"text": "bug", "usage": {"inputTokens": 40, "outputTokens": 10}}

    @guard.trace_and_validate(name="heavy_synthesize", model="us.anthropic.claude-haiku-4-5-20251001-v1:0")
    def heavy_synthesize(x: str) -> dict:
        time.sleep(0.015)
        return {"text": "detailed report", "usage": {"inputTokens": 900, "outputTokens": 300}}

    with guard.session():
        fast_classify("ticket 1")
        heavy_synthesize("ticket 1")

    raw_lines = trace_file.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 2
    first_json = json.loads(raw_lines[0])
    assert "trace_id" in first_json and "span_id" in first_json
    assert first_json["attributes"]["gen_ai.request.model"] == "us.amazon.nova-lite-v1:0"

    summary = summarize_traces(load_spans(trace_file))
    assert summary["total_traces"] == 1
    assert summary["total_spans"] == 2
    assert summary["latency_bottleneck_step"] == "heavy_synthesize"
    assert summary["cost_bottleneck_step"] == "heavy_synthesize"
    assert summary["overhead_p95_ms"] < 5.0
