"""Single-decorator SDK entrypoint: `AgentGuard` and `@guard.trace_and_validate(...)`."""

from __future__ import annotations

import functools
import inspect
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Type, TypeVar

from agent_guard.budget import AgentBudgetExceeded, BudgetTracker
from agent_guard.guardrails import (
    GuardrailViolation,
    InjectionDetector,
    PIIScrubber,
    validate_output_model,
)
from agent_guard.pricing import compute_cost_usd, estimate_tokens, extract_usage_from_result
from agent_guard.profiler import SpanRecord, TraceProfiler, new_span_id, now_unix_nano

F = TypeVar("F", bound=Callable[..., Any])

_ACTIVE_SESSION: ContextVar[Optional[BudgetTracker]] = ContextVar("agent_guard_active_session", default=None)
_ACTIVE_PARENT_SPAN: ContextVar[Optional[str]] = ContextVar("agent_guard_parent_span", default=None)


def _preview(value: Any, limit: int = 180) -> str:
    text = str(value).replace("\n", " ").strip()
    return text[:limit] + ("..." if len(text) > limit else "")


def _accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


class AgentGuard:
    """Drop-in guardrails, profiler, and budget breaker for any sync or async Python agent.

    Example:
        guard = AgentGuard(max_steps=8, max_usd=0.05, redact_pii=True, check_injection=True)

        @guard.trace_and_validate(model="us.amazon.nova-lite-v1:0", output_model=TicketTriage)
        def triage(prompt: str) -> str:
            return call_llm(prompt)
    """

    def __init__(
        self,
        *,
        max_steps: int = 8,
        max_usd: float = 0.05,
        max_identical_calls: int = 3,
        redact_pii: bool = True,
        check_injection: bool = True,
        trace_path: Optional[str | Path] = None,
        emit_otel_sdk: bool = True,
        service_name: str = "agent-guard-sdk",
    ) -> None:
        self.max_steps = max_steps
        self.max_usd = max_usd
        self.max_identical_calls = max_identical_calls
        self.redact_pii = redact_pii
        self.check_injection = check_injection
        self.scrubber = PIIScrubber()
        self.injection_detector = InjectionDetector()
        self.profiler = TraceProfiler(
            trace_path=trace_path,
            emit_otel_sdk=emit_otel_sdk,
            service_name=service_name,
        )

    @contextmanager
    def session(
        self,
        *,
        trace_id: Optional[str] = None,
        max_steps: Optional[int] = None,
        max_usd: Optional[float] = None,
        max_identical_calls: Optional[int] = None,
    ) -> Iterator[BudgetTracker]:
        """Group multiple decorated steps under one shared trace_id and budget cap."""
        tracker = BudgetTracker(
            max_steps=max_steps if max_steps is not None else self.max_steps,
            max_usd=max_usd if max_usd is not None else self.max_usd,
            max_identical_calls=(
                max_identical_calls if max_identical_calls is not None else self.max_identical_calls
            ),
            trace_id=trace_id or uuid.uuid4().hex,
        )
        token = _ACTIVE_SESSION.set(tracker)
        span_token = _ACTIVE_PARENT_SPAN.set(None)
        try:
            yield tracker
        finally:
            _ACTIVE_SESSION.reset(token)
            _ACTIVE_PARENT_SPAN.reset(span_token)

    def _get_tracker(self) -> BudgetTracker:
        active = _ACTIVE_SESSION.get()
        if active is not None:
            return active
        return BudgetTracker(
            max_steps=self.max_steps,
            max_usd=self.max_usd,
            max_identical_calls=self.max_identical_calls,
        )

    def _run_input_guardrails(
        self,
        *,
        step_name: str,
        model: str,
        kind: str,
        args: tuple[Any, ...],
        kwargs: Dict[str, Any],
        tracker: BudgetTracker,
        redact_pii: bool,
        check_injection: bool,
        check_input_injection: bool,
        span_id: str,
        parent_span_id: Optional[str],
        start_ns: int,
    ) -> tuple[tuple[Any, ...], Dict[str, Any], Dict[str, int], float]:
        t0 = time.perf_counter()

        # 1. Budget & loop pre-check BEFORE touching upstream LLM/tool
        est_usd = 0.0
        if kind == "llm":
            est_in = estimate_tokens(str(args) + str(kwargs))
            est_usd = compute_cost_usd(model, est_in, 128)
        try:
            tracker.check_before_step(step_name, args=args, kwargs=kwargs, estimated_step_usd=est_usd)
        except AgentBudgetExceeded as exc:
            overhead_ms = (time.perf_counter() - t0) * 1000.0
            self.profiler.record(
                SpanRecord(
                    trace_id=tracker.trace_id,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    name=step_name,
                    kind=kind,
                    model=model,
                    start_time_unix_nano=start_ns,
                    end_time_unix_nano=now_unix_nano(),
                    duration_ms=round(overhead_ms, 4),
                    ttft_ms=None,
                    guardrail_overhead_ms=round(overhead_ms, 4),
                    guardrail_overhead_us=round(overhead_ms * 1000.0, 2),
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    status="BUDGET_EXCEEDED",
                    error_type="AgentBudgetExceeded",
                    error_message=str(exc),
                    input_preview=_preview((args, kwargs)),
                    attributes={"agent_guard.budget_reason": exc.reason},
                )
            )
            raise

        # 2. Prompt injection check on inputs (if enabled)
        if check_injection and check_input_injection:
            findings = self.injection_detector.scan_value(args) + self.injection_detector.scan_value(kwargs)
            if findings:
                overhead_ms = (time.perf_counter() - t0) * 1000.0
                finding_dicts = [
                    {"rule_id": f.rule_id, "severity": f.severity, "matched_text": f.matched_text}
                    for f in findings
                ]
                exc = GuardrailViolation(
                    "prompt_injection",
                    f"Blocked input prompt injection in step '{step_name}': {findings[0].rule_id}",
                    findings=finding_dicts,
                    step_name=step_name,
                    trace_id=tracker.trace_id,
                )
                self.profiler.record(
                    SpanRecord(
                        trace_id=tracker.trace_id,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        name=step_name,
                        kind=kind,
                        model=model,
                        start_time_unix_nano=start_ns,
                        end_time_unix_nano=now_unix_nano(),
                        duration_ms=round(overhead_ms, 4),
                        ttft_ms=None,
                        guardrail_overhead_ms=round(overhead_ms, 4),
                        guardrail_overhead_us=round(overhead_ms * 1000.0, 2),
                        input_tokens=0,
                        output_tokens=0,
                        cost_usd=0.0,
                        status="BLOCKED",
                        error_type="GuardrailViolation",
                        error_message=str(exc),
                        input_preview=_preview((args, kwargs)),
                        attributes={"agent_guard.injection_rules": [f.rule_id for f in findings]},
                    )
                )
                raise exc

        # 3. Deterministic PII & secret scrubbing BEFORE upstream call
        redactions: Dict[str, int] = {}
        clean_args = args
        clean_kwargs = kwargs
        if redact_pii:
            args_scrub = self.scrubber.scrub_value(args)
            kwargs_scrub = self.scrubber.scrub_value(kwargs)
            clean_args = args_scrub.sanitized
            clean_kwargs = kwargs_scrub.sanitized
            for k, v in args_scrub.categories.items():
                redactions[k] = redactions.get(k, 0) + v
            for k, v in kwargs_scrub.categories.items():
                redactions[k] = redactions.get(k, 0) + v

        overhead_ms = (time.perf_counter() - t0) * 1000.0
        return clean_args, clean_kwargs, redactions, overhead_ms

    def _run_output_guardrails(
        self,
        *,
        raw_result: Any,
        step_name: str,
        model: str,
        kind: str,
        tracker: BudgetTracker,
        check_output_injection: bool,
        output_model: Optional[Type[Any]],
        span_id: str,
        parent_span_id: Optional[str],
        start_ns: int,
        overhead_ms_so_far: float,
        redactions: Dict[str, int],
        input_preview: str,
    ) -> tuple[Any, float, Optional[Exception]]:
        t0 = time.perf_counter()

        # Scan untrusted tool output for prompt injection
        if check_output_injection:
            findings = self.injection_detector.scan_value(raw_result)
            if findings:
                post_ms = (time.perf_counter() - t0) * 1000.0
                total_overhead = overhead_ms_so_far + post_ms
                finding_dicts = [
                    {"rule_id": f.rule_id, "severity": f.severity, "matched_text": f.matched_text}
                    for f in findings
                ]
                exc = GuardrailViolation(
                    "prompt_injection",
                    f"Blocked untrusted tool output injection in step '{step_name}': {findings[0].rule_id}",
                    findings=finding_dicts,
                    step_name=step_name,
                    trace_id=tracker.trace_id,
                )
                self.profiler.record(
                    SpanRecord(
                        trace_id=tracker.trace_id,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        name=step_name,
                        kind=kind,
                        model=model,
                        start_time_unix_nano=start_ns,
                        end_time_unix_nano=now_unix_nano(),
                        duration_ms=round((now_unix_nano() - start_ns) / 1_000_000.0, 4),
                        ttft_ms=None,
                        guardrail_overhead_ms=round(total_overhead, 4),
                        guardrail_overhead_us=round(total_overhead * 1000.0, 2),
                        input_tokens=0,
                        output_tokens=0,
                        cost_usd=0.0,
                        status="BLOCKED",
                        error_type="GuardrailViolation",
                        error_message=str(exc),
                        redactions=redactions,
                        input_preview=input_preview,
                        output_preview=_preview(raw_result),
                        attributes={"agent_guard.injection_rules": [f.rule_id for f in findings]},
                    )
                )
                raise exc

        if output_model is not None:
            try:
                validated = validate_output_model(raw_result, output_model)
                post_ms = (time.perf_counter() - t0) * 1000.0
                return validated, post_ms, None
            except Exception as err:
                post_ms = (time.perf_counter() - t0) * 1000.0
                return raw_result, post_ms, err

        post_ms = (time.perf_counter() - t0) * 1000.0
        return raw_result, post_ms, None

    def trace_and_validate(
        self,
        *,
        name: Optional[str] = None,
        kind: str = "llm",
        model: str = "local-mock",
        output_model: Optional[Type[Any]] = None,
        max_retries: int = 2,
        redact_pii: Optional[bool] = None,
        check_injection: Optional[bool] = None,
        untrusted_output: bool = False,
        estimate_tokens_if_missing: bool = True,
    ) -> Callable[[F], F]:
        """Wrap any sync or async LLM/tool callable with guardrails, profiling, and budget enforcement."""
        use_redact = self.redact_pii if redact_pii is None else redact_pii
        use_injection = self.check_injection if check_injection is None else check_injection

        def decorator(fn: F) -> F:
            step_name = name or fn.__name__
            pass_retry_error = _accepts_kwarg(fn, "validation_error")
            is_async = inspect.iscoroutinefunction(fn)

            if is_async:

                @functools.wraps(fn)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    tracker = self._get_tracker()
                    span_id = new_span_id()
                    parent_span_id = _ACTIVE_PARENT_SPAN.get()
                    start_ns = now_unix_nano()
                    wall_t0 = time.perf_counter()

                    clean_args, clean_kwargs, redactions, pre_overhead_ms = self._run_input_guardrails(
                        step_name=step_name,
                        model=model,
                        kind=kind,
                        args=args,
                        kwargs=kwargs,
                        tracker=tracker,
                        redact_pii=use_redact,
                        check_injection=use_injection,
                        check_input_injection=not untrusted_output,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        start_ns=start_ns,
                    )

                    input_preview = _preview((clean_args, clean_kwargs))
                    total_overhead_ms = pre_overhead_ms
                    total_in_tok = 0
                    total_out_tok = 0
                    ttft_ms: Optional[float] = None
                    last_err: Optional[Exception] = None
                    attempts = max(0, max_retries) + 1
                    retries_used = 0
                    call_kwargs = dict(clean_kwargs)
                    parent_tok = _ACTIVE_PARENT_SPAN.set(span_id)

                    try:
                        for attempt in range(attempts):
                            if attempt > 0 and pass_retry_error and last_err is not None:
                                call_kwargs["validation_error"] = str(last_err)
                            raw_result = await fn(*clean_args, **call_kwargs)
                            in_tok, out_tok, step_ttft = extract_usage_from_result(raw_result)
                            if estimate_tokens_if_missing and in_tok == 0 and out_tok == 0 and kind == "llm":
                                in_tok = estimate_tokens(str(clean_args) + str(clean_kwargs))
                                out_tok = estimate_tokens(str(raw_result))
                            total_in_tok += in_tok
                            total_out_tok += out_tok
                            if ttft_ms is None and step_ttft is not None:
                                ttft_ms = step_ttft

                            validated, post_ms, val_err = self._run_output_guardrails(
                                raw_result=raw_result,
                                step_name=step_name,
                                model=model,
                                kind=kind,
                                tracker=tracker,
                                check_output_injection=use_injection and (untrusted_output or kind == "tool"),
                                output_model=output_model,
                                span_id=span_id,
                                parent_span_id=parent_span_id,
                                start_ns=start_ns,
                                overhead_ms_so_far=total_overhead_ms,
                                redactions=redactions,
                                input_preview=input_preview,
                            )
                            total_overhead_ms += post_ms

                            if val_err is None:
                                cost_usd = compute_cost_usd(model, total_in_tok, total_out_tok) if kind == "llm" else 0.0
                                duration_ms = (time.perf_counter() - wall_t0) * 1000.0
                                status = "OK"
                                err_type = None
                                err_msg = None
                                try:
                                    tracker.record_step(
                                        step_name,
                                        input_tokens=total_in_tok,
                                        output_tokens=total_out_tok,
                                        cost_usd=cost_usd,
                                        args=clean_args,
                                        kwargs=clean_kwargs,
                                    )
                                except AgentBudgetExceeded as b_exc:
                                    status = "BUDGET_EXCEEDED"
                                    err_type = "AgentBudgetExceeded"
                                    err_msg = str(b_exc)
                                    self.profiler.record(
                                        SpanRecord(
                                            trace_id=tracker.trace_id,
                                            span_id=span_id,
                                            parent_span_id=parent_span_id,
                                            name=step_name,
                                            kind=kind,
                                            model=model,
                                            start_time_unix_nano=start_ns,
                                            end_time_unix_nano=now_unix_nano(),
                                            duration_ms=round(duration_ms, 4),
                                            ttft_ms=ttft_ms,
                                            guardrail_overhead_ms=round(total_overhead_ms, 4),
                                            guardrail_overhead_us=round(total_overhead_ms * 1000.0, 2),
                                            input_tokens=total_in_tok,
                                            output_tokens=total_out_tok,
                                            cost_usd=cost_usd,
                                            status=status,
                                            error_type=err_type,
                                            error_message=err_msg,
                                            retries=retries_used,
                                            redactions=redactions,
                                            input_preview=input_preview,
                                            output_preview=_preview(validated),
                                        )
                                    )
                                    raise

                                self.profiler.record(
                                    SpanRecord(
                                        trace_id=tracker.trace_id,
                                        span_id=span_id,
                                        parent_span_id=parent_span_id,
                                        name=step_name,
                                        kind=kind,
                                        model=model,
                                        start_time_unix_nano=start_ns,
                                        end_time_unix_nano=now_unix_nano(),
                                        duration_ms=round(duration_ms, 4),
                                        ttft_ms=ttft_ms,
                                        guardrail_overhead_ms=round(total_overhead_ms, 4),
                                        guardrail_overhead_us=round(total_overhead_ms * 1000.0, 2),
                                        input_tokens=total_in_tok,
                                        output_tokens=total_out_tok,
                                        cost_usd=cost_usd,
                                        status="OK",
                                        retries=retries_used,
                                        redactions=redactions,
                                        input_preview=input_preview,
                                        output_preview=_preview(validated),
                                    )
                                )
                                return validated

                            last_err = val_err
                            if attempt < attempts - 1:
                                retries_used += 1
                                continue

                        # Exhausted bounded schema retries
                        cost_usd = compute_cost_usd(model, total_in_tok, total_out_tok) if kind == "llm" else 0.0
                        duration_ms = (time.perf_counter() - wall_t0) * 1000.0
                        exc = GuardrailViolation(
                            "schema_validation_failed",
                            f"Output failed validation after {retries_used} retries in '{step_name}': {last_err}",
                            step_name=step_name,
                            trace_id=tracker.trace_id,
                        )
                        self.profiler.record(
                            SpanRecord(
                                trace_id=tracker.trace_id,
                                span_id=span_id,
                                parent_span_id=parent_span_id,
                                name=step_name,
                                kind=kind,
                                model=model,
                                start_time_unix_nano=start_ns,
                                end_time_unix_nano=now_unix_nano(),
                                duration_ms=round(duration_ms, 4),
                                ttft_ms=ttft_ms,
                                guardrail_overhead_ms=round(total_overhead_ms, 4),
                                guardrail_overhead_us=round(total_overhead_ms * 1000.0, 2),
                                input_tokens=total_in_tok,
                                output_tokens=total_out_tok,
                                cost_usd=cost_usd,
                                status="BLOCKED",
                                error_type="GuardrailViolation",
                                error_message=str(exc),
                                retries=retries_used,
                                redactions=redactions,
                                input_preview=input_preview,
                            )
                        )
                        raise exc
                    finally:
                        _ACTIVE_PARENT_SPAN.reset(parent_tok)

                return async_wrapper  # type: ignore[return-value]

            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                tracker = self._get_tracker()
                span_id = new_span_id()
                parent_span_id = _ACTIVE_PARENT_SPAN.get()
                start_ns = now_unix_nano()
                wall_t0 = time.perf_counter()

                clean_args, clean_kwargs, redactions, pre_overhead_ms = self._run_input_guardrails(
                    step_name=step_name,
                    model=model,
                    kind=kind,
                    args=args,
                    kwargs=kwargs,
                    tracker=tracker,
                    redact_pii=use_redact,
                    check_injection=use_injection,
                    check_input_injection=not untrusted_output,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    start_ns=start_ns,
                )

                input_preview = _preview((clean_args, clean_kwargs))
                total_overhead_ms = pre_overhead_ms
                total_in_tok = 0
                total_out_tok = 0
                ttft_ms: Optional[float] = None
                last_err: Optional[Exception] = None
                attempts = max(0, max_retries) + 1
                retries_used = 0
                call_kwargs = dict(clean_kwargs)
                parent_tok = _ACTIVE_PARENT_SPAN.set(span_id)

                try:
                    for attempt in range(attempts):
                        if attempt > 0 and pass_retry_error and last_err is not None:
                            call_kwargs["validation_error"] = str(last_err)
                        raw_result = fn(*clean_args, **call_kwargs)
                        in_tok, out_tok, step_ttft = extract_usage_from_result(raw_result)
                        if estimate_tokens_if_missing and in_tok == 0 and out_tok == 0 and kind == "llm":
                            in_tok = estimate_tokens(str(clean_args) + str(clean_kwargs))
                            out_tok = estimate_tokens(str(raw_result))
                        total_in_tok += in_tok
                        total_out_tok += out_tok
                        if ttft_ms is None and step_ttft is not None:
                            ttft_ms = step_ttft

                        validated, post_ms, val_err = self._run_output_guardrails(
                            raw_result=raw_result,
                            step_name=step_name,
                            model=model,
                            kind=kind,
                            tracker=tracker,
                            check_output_injection=use_injection and (untrusted_output or kind == "tool"),
                            output_model=output_model,
                            span_id=span_id,
                            parent_span_id=parent_span_id,
                            start_ns=start_ns,
                            overhead_ms_so_far=total_overhead_ms,
                            redactions=redactions,
                            input_preview=input_preview,
                        )
                        total_overhead_ms += post_ms

                        if val_err is None:
                            cost_usd = compute_cost_usd(model, total_in_tok, total_out_tok) if kind == "llm" else 0.0
                            duration_ms = (time.perf_counter() - wall_t0) * 1000.0
                            try:
                                tracker.record_step(
                                    step_name,
                                    input_tokens=total_in_tok,
                                    output_tokens=total_out_tok,
                                    cost_usd=cost_usd,
                                    args=clean_args,
                                    kwargs=clean_kwargs,
                                )
                            except AgentBudgetExceeded as b_exc:
                                self.profiler.record(
                                    SpanRecord(
                                        trace_id=tracker.trace_id,
                                        span_id=span_id,
                                        parent_span_id=parent_span_id,
                                        name=step_name,
                                        kind=kind,
                                        model=model,
                                        start_time_unix_nano=start_ns,
                                        end_time_unix_nano=now_unix_nano(),
                                        duration_ms=round(duration_ms, 4),
                                        ttft_ms=ttft_ms,
                                        guardrail_overhead_ms=round(total_overhead_ms, 4),
                                        guardrail_overhead_us=round(total_overhead_ms * 1000.0, 2),
                                        input_tokens=total_in_tok,
                                        output_tokens=total_out_tok,
                                        cost_usd=cost_usd,
                                        status="BUDGET_EXCEEDED",
                                        error_type="AgentBudgetExceeded",
                                        error_message=str(b_exc),
                                        retries=retries_used,
                                        redactions=redactions,
                                        input_preview=input_preview,
                                        output_preview=_preview(validated),
                                    )
                                )
                                raise

                            self.profiler.record(
                                SpanRecord(
                                    trace_id=tracker.trace_id,
                                    span_id=span_id,
                                    parent_span_id=parent_span_id,
                                    name=step_name,
                                    kind=kind,
                                    model=model,
                                    start_time_unix_nano=start_ns,
                                    end_time_unix_nano=now_unix_nano(),
                                    duration_ms=round(duration_ms, 4),
                                    ttft_ms=ttft_ms,
                                    guardrail_overhead_ms=round(total_overhead_ms, 4),
                                    guardrail_overhead_us=round(total_overhead_ms * 1000.0, 2),
                                    input_tokens=total_in_tok,
                                    output_tokens=total_out_tok,
                                    cost_usd=cost_usd,
                                    status="OK",
                                    retries=retries_used,
                                    redactions=redactions,
                                    input_preview=input_preview,
                                    output_preview=_preview(validated),
                                )
                            )
                            return validated

                        last_err = val_err
                        if attempt < attempts - 1:
                            retries_used += 1
                            continue

                    cost_usd = compute_cost_usd(model, total_in_tok, total_out_tok) if kind == "llm" else 0.0
                    duration_ms = (time.perf_counter() - wall_t0) * 1000.0
                    exc = GuardrailViolation(
                        "schema_validation_failed",
                        f"Output failed validation after {retries_used} retries in '{step_name}': {last_err}",
                        step_name=step_name,
                        trace_id=tracker.trace_id,
                    )
                    self.profiler.record(
                        SpanRecord(
                            trace_id=tracker.trace_id,
                            span_id=span_id,
                            parent_span_id=parent_span_id,
                            name=step_name,
                            kind=kind,
                            model=model,
                            start_time_unix_nano=start_ns,
                            end_time_unix_nano=now_unix_nano(),
                            duration_ms=round(duration_ms, 4),
                            ttft_ms=ttft_ms,
                            guardrail_overhead_ms=round(total_overhead_ms, 4),
                            guardrail_overhead_us=round(total_overhead_ms * 1000.0, 2),
                            input_tokens=total_in_tok,
                            output_tokens=total_out_tok,
                            cost_usd=cost_usd,
                            status="BLOCKED",
                            error_type="GuardrailViolation",
                            error_message=str(exc),
                            retries=retries_used,
                            redactions=redactions,
                            input_preview=input_preview,
                        )
                    )
                    raise exc
                finally:
                    _ACTIVE_PARENT_SPAN.reset(parent_tok)

            return sync_wrapper  # type: ignore[return-value]

        return decorator
