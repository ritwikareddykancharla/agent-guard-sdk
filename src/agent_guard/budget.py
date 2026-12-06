"""Primitive 3: Budget and loop circuit breakers.

Enforces hard `max_steps`, `max_usd`, and identical-tool-loop caps per trace session,
raising `AgentBudgetExceeded` before runaway tool loops burn spend.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


class AgentBudgetExceeded(RuntimeError):
    """Typed circuit-breaker exception raised when step, loop, or USD caps are hit."""

    def __init__(
        self,
        reason: str,
        steps_taken: int,
        spent_usd: float,
        cap_usd: float,
        *,
        max_steps: Optional[int] = None,
        trace_id: Optional[str] = None,
        step_name: Optional[str] = None,
    ) -> None:
        self.reason = reason
        self.steps_taken = steps_taken
        self.spent_usd = round(float(spent_usd), 8)
        self.cap_usd = round(float(cap_usd), 8)
        self.max_steps = max_steps
        self.trace_id = trace_id
        self.step_name = step_name
        super().__init__(
            f"AgentBudgetExceeded({reason}): steps={steps_taken}"
            + (f"/{max_steps}" if max_steps is not None else "")
            + f", spent=${self.spent_usd:.6f}, cap=${self.cap_usd:.6f}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": "AgentBudgetExceeded",
            "reason": self.reason,
            "steps_taken": self.steps_taken,
            "max_steps": self.max_steps,
            "spent_usd": self.spent_usd,
            "cap_usd": self.cap_usd,
            "trace_id": self.trace_id,
            "step_name": self.step_name,
        }


def _signature_for_call(step_name: str, args: tuple[Any, ...], kwargs: Dict[str, Any]) -> str:
    try:
        serialized = json.dumps(
            {"step": step_name, "args": args, "kwargs": kwargs},
            sort_keys=True,
            default=str,
        )
    except Exception:
        serialized = f"{step_name}:{repr(args)}:{repr(kwargs)}"
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


@dataclass
class BudgetTracker:
    """Mutable budget state for one agent trace session."""

    max_steps: int = 8
    max_usd: float = 0.05
    max_identical_calls: int = 3
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    steps_taken: int = 0
    spent_usd: float = 0.0
    max_step_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    _call_signatures: Dict[str, int] = field(default_factory=dict)

    def check_before_step(
        self,
        step_name: str,
        args: tuple[Any, ...] = (),
        kwargs: Optional[Dict[str, Any]] = None,
        estimated_step_usd: float = 0.0,
    ) -> None:
        """Fail fast BEFORE calling the wrapped function if step, loop, or USD caps would be breached."""
        if self.steps_taken >= self.max_steps:
            raise AgentBudgetExceeded(
                reason="max_steps_exceeded",
                steps_taken=self.steps_taken,
                spent_usd=self.spent_usd,
                cap_usd=self.max_usd,
                max_steps=self.max_steps,
                trace_id=self.trace_id,
                step_name=step_name,
            )

        projected_step = max(estimated_step_usd, self.max_step_cost_usd) if estimated_step_usd > 0.0 else 0.0
        if self.spent_usd >= self.max_usd or (
            projected_step > 0.0 and (self.spent_usd + projected_step) > self.max_usd
        ):
            raise AgentBudgetExceeded(
                reason="max_usd_exceeded",
                steps_taken=self.steps_taken,
                spent_usd=self.spent_usd,
                cap_usd=self.max_usd,
                max_steps=self.max_steps,
                trace_id=self.trace_id,
                step_name=step_name,
            )

        if self.max_identical_calls > 0:
            sig = _signature_for_call(step_name, args, kwargs or {})
            count = self._call_signatures.get(sig, 0)
            if count >= self.max_identical_calls:
                raise AgentBudgetExceeded(
                    reason="identical_tool_loop_detected",
                    steps_taken=self.steps_taken,
                    spent_usd=self.spent_usd,
                    cap_usd=self.max_usd,
                    max_steps=self.max_steps,
                    trace_id=self.trace_id,
                    step_name=step_name,
                )

    def record_step(
        self,
        step_name: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        args: tuple[Any, ...] = (),
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.steps_taken += 1
        self.total_input_tokens += max(0, int(input_tokens))
        self.total_output_tokens += max(0, int(output_tokens))
        step_cost = max(0.0, float(cost_usd))
        if step_cost > self.max_step_cost_usd:
            self.max_step_cost_usd = step_cost
        self.spent_usd = round(self.spent_usd + step_cost, 8)

        if self.max_identical_calls > 0:
            sig = _signature_for_call(step_name, args, kwargs or {})
            self._call_signatures[sig] = self._call_signatures.get(sig, 0) + 1

        if self.spent_usd > self.max_usd:
            raise AgentBudgetExceeded(
                reason="max_usd_exceeded",
                steps_taken=self.steps_taken,
                spent_usd=self.spent_usd,
                cap_usd=self.max_usd,
                max_steps=self.max_steps,
                trace_id=self.trace_id,
                step_name=step_name,
            )
