"""agent-guard-sdk: Drop-in Python guardrails, profiler, budget breaker, and trace-to-eval CLI."""

from agent_guard.budget import AgentBudgetExceeded, BudgetTracker
from agent_guard.decorator import AgentGuard
from agent_guard.guardrails import (
    GuardrailViolation,
    InjectionDetector,
    InjectionFinding,
    PIIScrubber,
    RedactionFinding,
    ScrubResult,
    validate_output_model,
)
from agent_guard.pricing import MODEL_PRICING, compute_cost_usd
from agent_guard.profiler import (
    SpanRecord,
    TraceProfiler,
    export_eval_cases,
    load_spans,
    render_ascii_report,
    summarize_traces,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AgentGuard",
    "AgentBudgetExceeded",
    "BudgetTracker",
    "GuardrailViolation",
    "InjectionDetector",
    "InjectionFinding",
    "PIIScrubber",
    "RedactionFinding",
    "ScrubResult",
    "SpanRecord",
    "TraceProfiler",
    "MODEL_PRICING",
    "compute_cost_usd",
    "export_eval_cases",
    "load_spans",
    "render_ascii_report",
    "summarize_traces",
    "validate_output_model",
]
