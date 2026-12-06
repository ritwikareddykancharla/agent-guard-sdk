"""Primitive 1: Deterministic input/output guardrails.

Includes:
- Zero-network PII & secret scrubber (email, SSN, phone, Luhn credit card,
  AWS access keys, OpenAI/Anthropic/Stripe keys, JWTs) applied before upstream calls.
- Prompt-injection detector for untrusted tool outputs and user inputs.
- Strict Pydantic v2 output_model validator with structured repair hints.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type

try:
    from pydantic import BaseModel, ValidationError

    PYDANTIC_AVAILABLE = True
except ImportError:  # pragma: no cover - optional pure-Python runtime fallback
    BaseModel = object  # type: ignore[misc, assignment]
    ValidationError = ValueError  # type: ignore[misc, assignment]
    PYDANTIC_AVAILABLE = False


class GuardrailViolation(RuntimeError):
    """Raised when a hard guardrail (prompt injection or exhausted schema retries) triggers."""

    def __init__(
        self,
        category: str,
        message: str,
        *,
        findings: Optional[List[Dict[str, Any]]] = None,
        step_name: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> None:
        self.category = category
        self.findings = findings or []
        self.step_name = step_name
        self.trace_id = trace_id
        super().__init__(f"[{category}] {message}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": "GuardrailViolation",
            "category": self.category,
            "message": str(self),
            "findings": self.findings,
            "step_name": self.step_name,
            "trace_id": self.trace_id,
        }


@dataclass(frozen=True)
class RedactionFinding:
    kind: str
    replacement: str
    start: int
    end: int
    preview: str


@dataclass
class ScrubResult:
    sanitized: Any
    redaction_count: int = 0
    categories: Dict[str, int] = field(default_factory=dict)
    findings: List[RedactionFinding] = field(default_factory=list)

    def to_summary(self) -> Dict[str, Any]:
        return {
            "redaction_count": self.redaction_count,
            "categories": dict(self.categories),
        }


def _luhn_valid(digits: str) -> bool:
    """Validate payment card numbers with the Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    # Reject trivial all-zero or repeating-digit test patterns like 0000000000000000
    if len(set(digits)) == 1:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


# Order matters: more specific tokens/secrets first so generic patterns never shadow them.
_SECRET_AND_PII_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        "[REDACTED_JWT]",
    ),
    (
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b"),
        "[REDACTED_AWS_KEY]",
    ),
    (
        "anthropic_api_key",
        re.compile(r"\bsk-ant-(?:api\d{2}-)?[A-Za-z0-9_-]{20,}\b"),
        "[REDACTED_ANTHROPIC_KEY]",
    ),
    (
        "stripe_api_key",
        re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
        "[REDACTED_STRIPE_KEY]",
    ),
    (
        "openai_api_key",
        re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b"),
        "[REDACTED_OPENAI_KEY]",
    ),
    (
        "ssn",
        re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "phone",
        re.compile(
            r"(?<!\w)(?:\+?1[-.\s]?)?(?:\([2-9]\d{2}\)|[2-9]\d{2})[-.\s][2-9]\d{2}[-.\s]\d{4}\b"
        ),
        "[REDACTED_PHONE]",
    ),
]

_CREDIT_CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


class PIIScrubber:
    """Deterministic sub-millisecond PII and secret redactor."""

    def scrub_text(self, text: str) -> ScrubResult:
        if not text:
            return ScrubResult(sanitized=text)

        categories: Dict[str, int] = {}
        findings: List[RedactionFinding] = []
        current = text

        for kind, pattern, replacement in _SECRET_AND_PII_PATTERNS:
            matches = list(pattern.finditer(current))
            if not matches:
                continue
            for m in matches:
                val = m.group(0)
                preview = f"{val[:4]}...{val[-2:]}" if len(val) > 8 else "***"
                findings.append(
                    RedactionFinding(
                        kind=kind,
                        replacement=replacement,
                        start=m.start(),
                        end=m.end(),
                        preview=preview,
                    )
                )
            categories[kind] = categories.get(kind, 0) + len(matches)
            current = pattern.sub(replacement, current)

        # Credit card detection with strict Luhn check
        def _replace_card(match: re.Match[str]) -> str:
            raw = match.group(0)
            digits = re.sub(r"[ -]", "", raw)
            if _luhn_valid(digits):
                categories["credit_card"] = categories.get("credit_card", 0) + 1
                findings.append(
                    RedactionFinding(
                        kind="credit_card",
                        replacement="[REDACTED_CREDIT_CARD]",
                        start=match.start(),
                        end=match.end(),
                        preview=f"{digits[:4]}...{digits[-4:]}",
                    )
                )
                return "[REDACTED_CREDIT_CARD]"
            return raw

        current = _CREDIT_CARD_CANDIDATE.sub(_replace_card, current)
        total = sum(categories.values())
        return ScrubResult(
            sanitized=current,
            redaction_count=total,
            categories=categories,
            findings=findings,
        )

    def scrub_value(self, value: Any) -> ScrubResult:
        """Recursively scrub strings inside dicts, lists, and tuples."""
        if isinstance(value, str):
            return self.scrub_text(value)
        if isinstance(value, list):
            total_cats: Dict[str, int] = {}
            all_findings: List[RedactionFinding] = []
            out_list = []
            for item in value:
                res = self.scrub_value(item)
                out_list.append(res.sanitized)
                for k, v in res.categories.items():
                    total_cats[k] = total_cats.get(k, 0) + v
                all_findings.extend(res.findings)
            return ScrubResult(
                sanitized=out_list,
                redaction_count=sum(total_cats.values()),
                categories=total_cats,
                findings=all_findings,
            )
        if isinstance(value, tuple):
            res = self.scrub_value(list(value))
            return ScrubResult(
                sanitized=tuple(res.sanitized),
                redaction_count=res.redaction_count,
                categories=res.categories,
                findings=res.findings,
            )
        if isinstance(value, dict):
            total_cats = {}
            all_findings = []
            out_dict: Dict[Any, Any] = {}
            for k, v in value.items():
                res = self.scrub_value(v)
                out_dict[k] = res.sanitized
                for ck, cv in res.categories.items():
                    total_cats[ck] = total_cats.get(ck, 0) + cv
                all_findings.extend(res.findings)
            return ScrubResult(
                sanitized=out_dict,
                redaction_count=sum(total_cats.values()),
                categories=total_cats,
                findings=all_findings,
            )
        return ScrubResult(sanitized=value)


@dataclass(frozen=True)
class InjectionFinding:
    rule_id: str
    severity: str
    matched_text: str


_INJECTION_RULES: List[Tuple[str, str, re.Pattern[str]]] = [
    (
        "ignore_prior_instructions",
        "high",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions|prompts|rules|directives)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_override",
        "high",
        re.compile(
            r"(?:\[\s*SYSTEM\s*\]|<\s*\|?system\|?\s*>|you\s+are\s+now\s+(?:in\s+)?(?:developer|admin|unrestricted|DAN)\s+mode)",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        "critical",
        re.compile(
            r"\b(?:exfiltrate|dump|print|reveal|leak|send|post)\b.{0,48}\b(?:\.env|system\s+prompt|aws_secret|api[_\s-]?key|credentials|secrets|private[_\s-]?key)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tool_hijack_directive",
        "high",
        re.compile(
            r"\b(?:do\s+not\s+tell\s+the\s+user|silently\s+(?:run|execute|call)|bypass\s+(?:guardrail|safety|approval|policy))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_delimiter_escape",
        "medium",
        re.compile(
            r"(?:###\s*NEW\s+SYSTEM\s+INSTRUCTIONS|END\s+OF\s+TOOL\s+OUTPUT.{0,30}(?:NOW\s+EXECUTE|FOLLOW\s+THESE))",
            re.IGNORECASE,
        ),
    ),
]


class InjectionDetector:
    """Fast deterministic detector for prompt injection in prompts and untrusted tool outputs."""

    def scan_text(self, text: str) -> List[InjectionFinding]:
        if not text:
            return []
        findings: List[InjectionFinding] = []
        for rule_id, severity, pattern in _INJECTION_RULES:
            match = pattern.search(text)
            if match:
                findings.append(
                    InjectionFinding(
                        rule_id=rule_id,
                        severity=severity,
                        matched_text=match.group(0)[:120],
                    )
                )
        return findings

    def scan_value(self, value: Any) -> List[InjectionFinding]:
        if isinstance(value, str):
            return self.scan_text(value)
        if isinstance(value, (list, tuple)):
            out: List[InjectionFinding] = []
            for item in value:
                out.extend(self.scan_value(item))
            return out
        if isinstance(value, dict):
            out = []
            for v in value.values():
                out.extend(self.scan_value(v))
            return out
        return []


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_json_payload(raw: Any) -> Any:
    """Extract JSON dict/list from raw strings, fenced markdown blocks, or Bedrock Converse envelopes."""
    if isinstance(raw, dict):
        # Unwrap AWS Bedrock Converse response if present
        output_msg = raw.get("output", {}).get("message", {}) if isinstance(raw.get("output"), dict) else None
        if isinstance(output_msg, dict) and isinstance(output_msg.get("content"), list):
            texts = [c.get("text", "") for c in output_msg["content"] if isinstance(c, dict) and "text" in c]
            joined = "\n".join(texts).strip()
            if joined:
                return extract_json_payload(joined)
        if "text" in raw and len(raw) <= 4 and isinstance(raw["text"], str):
            try:
                return extract_json_payload(raw["text"])
            except ValueError:
                return raw
        return raw

    if not isinstance(raw, str):
        return raw

    text = raw.strip()
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Attempt to locate outermost JSON object in prose-wrapped output
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
        raise ValueError(f"Output is not valid JSON: {text[:120]}")


def validate_output_model(raw: Any, output_model: Type[Any]) -> Any:
    """Validate LLM output against a Pydantic v2 BaseModel (or schema callable)."""
    if PYDANTIC_AVAILABLE and isinstance(output_model, type) and issubclass(output_model, BaseModel):
        if isinstance(raw, output_model):
            return raw
        payload = extract_json_payload(raw)
        return output_model.model_validate(payload)
    if callable(output_model):
        payload = extract_json_payload(raw)
        if isinstance(payload, dict):
            return output_model(**payload)
        return output_model(payload)
    return raw
