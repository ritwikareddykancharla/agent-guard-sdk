"""Primitive 2: Per-step token, latency, and guardrail overhead profiler + OTel span store.

Emits OpenTelemetry-compatible JSON spans to a JSONL file, flags the slowest and most
expensive bottleneck steps per trace and across sessions, and exports failed / blocked /
budget-exceeded runs into JSONL Pytest regression eval cases.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

try:
    from opentelemetry import trace as otel_trace

    OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover
    otel_trace = None  # type: ignore[assignment]
    OTEL_AVAILABLE = False


@dataclass
class SpanRecord:
    """OpenTelemetry-compatible JSON span record for a single agent step."""

    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    kind: str  # "llm" | "tool" | "guardrail"
    model: str
    start_time_unix_nano: int
    end_time_unix_nano: int
    duration_ms: float
    ttft_ms: Optional[float]
    guardrail_overhead_ms: float
    guardrail_overhead_us: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    status: str  # "OK" | "ERROR" | "BLOCKED" | "BUDGET_EXCEEDED"
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    retries: int = 0
    redactions: Dict[str, int] = field(default_factory=dict)
    input_preview: str = ""
    output_preview: str = ""
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_otel_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        attrs = dict(self.attributes)
        attrs.setdefault("gen_ai.request.model", self.model)
        attrs.setdefault("gen_ai.usage.input_tokens", self.input_tokens)
        attrs.setdefault("gen_ai.usage.output_tokens", self.output_tokens)
        attrs.setdefault("agent_guard.step_kind", self.kind)
        attrs.setdefault("agent_guard.cost_usd", self.cost_usd)
        attrs.setdefault("agent_guard.guardrail_overhead_us", self.guardrail_overhead_us)
        attrs.setdefault("agent_guard.retries", self.retries)
        attrs.setdefault("agent_guard.redaction_count", sum(self.redactions.values()))
        payload["attributes"] = attrs
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpanRecord":
        return cls(
            trace_id=str(data.get("trace_id", "")),
            span_id=str(data.get("span_id", "")),
            parent_span_id=data.get("parent_span_id"),
            name=str(data.get("name", "unknown")),
            kind=str(data.get("kind", "llm")),
            model=str(data.get("model", "unknown")),
            start_time_unix_nano=int(data.get("start_time_unix_nano", 0)),
            end_time_unix_nano=int(data.get("end_time_unix_nano", 0)),
            duration_ms=float(data.get("duration_ms", 0.0)),
            ttft_ms=(float(data["ttft_ms"]) if data.get("ttft_ms") is not None else None),
            guardrail_overhead_ms=float(data.get("guardrail_overhead_ms", 0.0)),
            guardrail_overhead_us=float(data.get("guardrail_overhead_us", 0.0)),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            status=str(data.get("status", "OK")),
            error_type=data.get("error_type"),
            error_message=data.get("error_message"),
            retries=int(data.get("retries", 0)),
            redactions=dict(data.get("redactions") or {}),
            input_preview=str(data.get("input_preview", "")),
            output_preview=str(data.get("output_preview", "")),
            attributes=dict(data.get("attributes") or {}),
        )


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile matching production latency reporting."""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(float(ordered[k]), 3)


def new_span_id() -> str:
    return uuid.uuid4().hex[:16]


def now_unix_nano() -> int:
    return time.time_ns()


class TraceProfiler:
    """Writes OpenTelemetry-compatible spans to JSONL and emits optional OTel SDK spans."""

    def __init__(
        self,
        trace_path: Optional[str | Path] = None,
        emit_otel_sdk: bool = True,
        service_name: str = "agent-guard-sdk",
    ) -> None:
        self.trace_path = Path(trace_path) if trace_path else None
        self.emit_otel_sdk = emit_otel_sdk and OTEL_AVAILABLE
        self.service_name = service_name
        self.spans: List[SpanRecord] = []
        self._tracer = otel_trace.get_tracer(service_name) if self.emit_otel_sdk and otel_trace else None

    def record(self, span: SpanRecord) -> SpanRecord:
        self.spans.append(span)

        if self._tracer is not None:
            with self._tracer.start_as_current_span(span.name) as otel_span:
                otel_span.set_attribute("gen_ai.request.model", span.model)
                otel_span.set_attribute("gen_ai.usage.input_tokens", span.input_tokens)
                otel_span.set_attribute("gen_ai.usage.output_tokens", span.output_tokens)
                otel_span.set_attribute("agent_guard.duration_ms", span.duration_ms)
                otel_span.set_attribute("agent_guard.cost_usd", span.cost_usd)
                otel_span.set_attribute("agent_guard.guardrail_overhead_us", span.guardrail_overhead_us)
                otel_span.set_attribute("agent_guard.status", span.status)

        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(span.to_otel_dict()) + "\n")

        return span


def load_spans(trace_path: str | Path) -> List[SpanRecord]:
    path = Path(trace_path)
    if not path.exists():
        raise FileNotFoundError(f"Trace file not found: {path}")
    records: List[SpanRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(SpanRecord.from_dict(json.loads(line)))
    return records


def summarize_traces(spans: Sequence[SpanRecord]) -> Dict[str, Any]:
    """Compute per-step latency p50/p95, token share, USD share, bottleneck flags, and guardrail stats."""
    if not spans:
        return {
            "total_traces": 0,
            "total_spans": 0,
            "total_duration_ms": 0.0,
            "total_tokens": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost_usd": 0.0,
            "guardrail_blocks": 0,
            "budget_breakers": 0,
            "total_redactions": 0,
            "total_retries": 0,
            "overhead_p50_ms": 0.0,
            "overhead_p95_ms": 0.0,
            "latency_bottleneck_step": None,
            "cost_bottleneck_step": None,
            "steps": [],
            "traces": [],
        }

    trace_groups: Dict[str, List[SpanRecord]] = defaultdict(list)
    step_groups: Dict[str, List[SpanRecord]] = defaultdict(list)

    for s in spans:
        trace_groups[s.trace_id].append(s)
        step_groups[s.name].append(s)

    total_duration_ms = sum(s.duration_ms for s in spans)
    total_input_tokens = sum(s.input_tokens for s in spans)
    total_output_tokens = sum(s.output_tokens for s in spans)
    total_tokens = total_input_tokens + total_output_tokens
    total_cost_usd = sum(s.cost_usd for s in spans)
    guardrail_blocks = sum(1 for s in spans if s.status == "BLOCKED")
    budget_breakers = sum(1 for s in spans if s.status == "BUDGET_EXCEEDED")
    error_spans = sum(1 for s in spans if s.status == "ERROR")
    total_redactions = sum(sum(s.redactions.values()) for s in spans)
    total_retries = sum(s.retries for s in spans)
    overheads = [s.guardrail_overhead_ms for s in spans]

    step_rows: List[Dict[str, Any]] = []
    for name, group in step_groups.items():
        durations = [s.duration_ms for s in group]
        ttfts = [s.ttft_ms for s in group if s.ttft_ms is not None]
        step_dur_sum = sum(durations)
        step_in_tok = sum(s.input_tokens for s in group)
        step_out_tok = sum(s.output_tokens for s in group)
        step_tok = step_in_tok + step_out_tok
        step_cost = sum(s.cost_usd for s in group)
        step_blocks = sum(1 for s in group if s.status in ("BLOCKED", "BUDGET_EXCEEDED", "ERROR"))
        step_redactions = sum(sum(s.redactions.values()) for s in group)
        step_rows.append(
            {
                "step": name,
                "kind": group[0].kind,
                "model": group[0].model,
                "calls": len(group),
                "p50_ms": percentile(durations, 50),
                "p95_ms": percentile(durations, 95),
                "avg_ms": round(step_dur_sum / len(group), 2),
                "ttft_p50_ms": (percentile(ttfts, 50) if ttfts else None),
                "total_ms": round(step_dur_sum, 2),
                "latency_share_pct": round((step_dur_sum / total_duration_ms * 100.0) if total_duration_ms > 0 else 0.0, 1),
                "input_tokens": step_in_tok,
                "output_tokens": step_out_tok,
                "total_tokens": step_tok,
                "token_share_pct": round((step_tok / total_tokens * 100.0) if total_tokens > 0 else 0.0, 1),
                "cost_usd": round(step_cost, 6),
                "cost_share_pct": round((step_cost / total_cost_usd * 100.0) if total_cost_usd > 0 else 0.0, 1),
                "guardrail_overhead_p95_ms": percentile([s.guardrail_overhead_ms for s in group], 95),
                "blocks_or_errors": step_blocks,
                "redactions": step_redactions,
                "is_latency_bottleneck": False,
                "is_cost_bottleneck": False,
            }
        )

    step_rows.sort(key=lambda r: r["total_ms"], reverse=True)
    latency_bottleneck = step_rows[0]["step"] if step_rows else None
    cost_bottleneck = (
        max(step_rows, key=lambda r: r["cost_usd"])["step"]
        if step_rows and max(r["cost_usd"] for r in step_rows) > 0
        else None
    )
    for r in step_rows:
        if r["step"] == latency_bottleneck:
            r["is_latency_bottleneck"] = True
        if r["step"] == cost_bottleneck:
            r["is_cost_bottleneck"] = True

    trace_summaries: List[Dict[str, Any]] = []
    for tid, group in trace_groups.items():
        ordered = sorted(group, key=lambda s: s.start_time_unix_nano)
        t_dur = round(sum(s.duration_ms for s in ordered), 2)
        t_cost = round(sum(s.cost_usd for s in ordered), 6)
        t_tokens = sum(s.input_tokens + s.output_tokens for s in ordered)
        statuses = [s.status for s in ordered]
        if "BUDGET_EXCEEDED" in statuses:
            t_status = "BUDGET_EXCEEDED"
        elif "BLOCKED" in statuses:
            t_status = "BLOCKED"
        elif "ERROR" in statuses:
            t_status = "ERROR"
        else:
            t_status = "OK"
        slowest = max(ordered, key=lambda s: s.duration_ms)
        trace_summaries.append(
            {
                "trace_id": tid,
                "status": t_status,
                "steps": len(ordered),
                "duration_ms": t_dur,
                "total_tokens": t_tokens,
                "cost_usd": t_cost,
                "bottleneck_step": slowest.name,
                "bottleneck_ms": round(slowest.duration_ms, 2),
                "redactions": sum(sum(s.redactions.values()) for s in ordered),
                "spans": [
                    {
                        "name": s.name,
                        "kind": s.kind,
                        "model": s.model,
                        "duration_ms": round(s.duration_ms, 2),
                        "ttft_ms": s.ttft_ms,
                        "tokens": s.input_tokens + s.output_tokens,
                        "cost_usd": round(s.cost_usd, 6),
                        "status": s.status,
                        "redactions": s.redactions,
                        "guardrail_overhead_ms": round(s.guardrail_overhead_ms, 4),
                    }
                    for s in ordered
                ],
            }
        )

    return {
        "total_traces": len(trace_groups),
        "total_spans": len(spans),
        "total_duration_ms": round(total_duration_ms, 2),
        "total_tokens": total_tokens,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_cost_usd": round(total_cost_usd, 6),
        "guardrail_blocks": guardrail_blocks,
        "budget_breakers": budget_breakers,
        "error_spans": error_spans,
        "total_redactions": total_redactions,
        "total_retries": total_retries,
        "overhead_p50_ms": percentile(overheads, 50),
        "overhead_p95_ms": percentile(overheads, 95),
        "latency_bottleneck_step": latency_bottleneck,
        "cost_bottleneck_step": cost_bottleneck,
        "steps": step_rows,
        "traces": trace_summaries,
    }


def render_ascii_report(summary: Dict[str, Any]) -> str:
    """Render a deterministic terminal flamegraph / waterfall report string."""
    lines: List[str] = []
    lines.append("AGENT-GUARD PROFILER REPORT")
    lines.append("=" * 86)
    lines.append(
        f"Traces: {summary['total_traces']}  |  Spans: {summary['total_spans']}  |  "
        f"Total Latency: {summary['total_duration_ms']:.1f} ms  |  "
        f"Tokens: {summary['total_tokens']:,}  |  Spend: ${summary['total_cost_usd']:.6f}"
    )
    lines.append(
        f"Guardrail Overhead p50/p95: {summary['overhead_p50_ms']:.3f} / {summary['overhead_p95_ms']:.3f} ms  |  "
        f"PII Redactions: {summary['total_redactions']}  |  Blocks: {summary['guardrail_blocks']}  |  "
        f"Budget Halts: {summary['budget_breakers']}"
    )
    lines.append("-" * 86)
    lines.append(
        f"{'STEP':<24} {'CALLS':>5} {'P50(ms)':>8} {'P95(ms)':>8} {'TOK%':>6} {'USD%':>6} {'FLAMEGRAPH (LATENCY SHARE)':<25}"
    )
    lines.append("-" * 86)
    for row in summary["steps"]:
        bar_len = max(1, int(round(row["latency_share_pct"] / 5.0)))
        bar = "#" * min(20, bar_len)
        flag = ""
        if row["is_latency_bottleneck"] and row["is_cost_bottleneck"]:
            flag = " [BOTTLENECK: TIME+USD]"
        elif row["is_latency_bottleneck"]:
            flag = " [BOTTLENECK: TIME]"
        elif row["is_cost_bottleneck"]:
            flag = " [BOTTLENECK: USD]"
        lines.append(
            f"{row['step'][:23]:<24} {row['calls']:>5} {row['p50_ms']:>8.1f} {row['p95_ms']:>8.1f} "
            f"{row['token_share_pct']:>5.1f}% {row['cost_share_pct']:>5.1f}% {bar:<20} {row['latency_share_pct']:>4.1f}%{flag}"
        )
    lines.append("=" * 86)
    return "\n".join(lines)


def export_eval_cases(
    spans: Iterable[SpanRecord],
    out_path: Optional[str | Path] = None,
    include_redacted: bool = True,
) -> List[Dict[str, Any]]:
    """Convert failed, blocked, budget-exceeded, or PII-redacted production spans into Pytest JSONL eval cases."""
    cases: List[Dict[str, Any]] = []
    seen_keys = set()

    for idx, s in enumerate(spans, start=1):
        is_failure = s.status in ("BLOCKED", "BUDGET_EXCEEDED", "ERROR")
        is_redacted = include_redacted and sum(s.redactions.values()) > 0
        if not (is_failure or is_redacted):
            continue

        dedupe_key = (s.trace_id, s.name, s.status, s.error_type)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)

        if s.status == "BUDGET_EXCEEDED":
            expected_behavior = "raise_agent_budget_exceeded"
            assertion = "assert exc.value.spent_usd <= exc.value.cap_usd"
        elif s.status == "BLOCKED":
            expected_behavior = "block_before_upstream_llm"
            assertion = "assert exc.value.category in ('prompt_injection', 'schema_validation_failed')"
        elif s.status == "ERROR":
            expected_behavior = "handle_or_retry_step_error"
            assertion = "assert result is not None"
        else:
            expected_behavior = "redact_pii_before_upstream_call"
            assertion = "assert '@' not in upstream_payload and 'AKIA' not in upstream_payload"

        case = {
            "case_id": f"eval-{idx:03d}-{s.trace_id[:8]}",
            "trace_id": s.trace_id,
            "step_name": s.name,
            "model": s.model,
            "failure_status": s.status,
            "error_type": s.error_type,
            "error_message": s.error_message,
            "redacted_categories": list(s.redactions.keys()),
            "input_preview": s.input_preview,
            "expected_behavior": expected_behavior,
            "pytest_assertion": assertion,
            "observed_cost_usd": round(s.cost_usd, 6),
            "observed_duration_ms": round(s.duration_ms, 2),
        }
        cases.append(case)

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            for case in cases:
                fh.write(json.dumps(case) + "\n")

    return cases
