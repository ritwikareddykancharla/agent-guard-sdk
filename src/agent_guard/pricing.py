"""Per-model token pricing table and cost calculation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ModelPricing:
    input_per_1m_usd: float
    output_per_1m_usd: float
    provider: str
    display_name: str


# Published on-demand token pricing (USD per 1,000,000 tokens).
MODEL_PRICING: Dict[str, ModelPricing] = {
    "us.amazon.nova-lite-v1:0": ModelPricing(0.06, 0.24, "aws_bedrock", "Amazon Nova Lite"),
    "amazon.nova-lite-v1:0": ModelPricing(0.06, 0.24, "aws_bedrock", "Amazon Nova Lite"),
    "us.amazon.nova-micro-v1:0": ModelPricing(0.035, 0.14, "aws_bedrock", "Amazon Nova Micro"),
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": ModelPricing(1.00, 5.00, "aws_bedrock", "Claude Haiku 4.5"),
    "anthropic.claude-haiku-4-5-20251001-v1:0": ModelPricing(1.00, 5.00, "aws_bedrock", "Claude Haiku 4.5"),
    "us.anthropic.claude-3-5-haiku-20241022-v1:0": ModelPricing(0.80, 4.00, "aws_bedrock", "Claude 3.5 Haiku"),
    "us.anthropic.claude-sonnet-4-20250514-v1:0": ModelPricing(3.00, 15.00, "aws_bedrock", "Claude Sonnet 4"),
    "gpt-4o-mini": ModelPricing(0.15, 0.60, "openai", "GPT-4o Mini"),
    "gpt-4o": ModelPricing(2.50, 10.00, "openai", "GPT-4o"),
    "claude-haiku-4-5": ModelPricing(1.00, 5.00, "anthropic", "Claude Haiku 4.5"),
    "local-mock": ModelPricing(0.06, 0.24, "local", "Local Mock"),
}

DEFAULT_PRICING = ModelPricing(0.50, 1.50, "custom", "Custom Model")


def get_model_pricing(model: str) -> ModelPricing:
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]
    lower = model.lower()
    for key, pricing in MODEL_PRICING.items():
        if key in lower or lower in key:
            return pricing
    return DEFAULT_PRICING


def compute_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute exact USD cost for a single step."""
    pricing = get_model_pricing(model)
    in_cost = (max(0, input_tokens) / 1_000_000.0) * pricing.input_per_1m_usd
    out_cost = (max(0, output_tokens) / 1_000_000.0) * pricing.output_per_1m_usd
    return round(in_cost + out_cost, 8)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~4 chars/token) when usage metadata is omitted."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def extract_usage_from_result(result: object) -> Tuple[int, int, float | None]:
    """Extract (input_tokens, output_tokens, ttft_ms) from common LLM response payloads.

    Supports AWS Bedrock Converse dicts, OpenAI/Anthropic SDK objects, and custom dicts.
    """
    if isinstance(result, dict):
        # AWS Bedrock Converse format: {"usage": {"inputTokens": ..., "outputTokens": ...}}
        usage = result.get("usage")
        ttft = result.get("ttft_ms")
        if isinstance(usage, dict):
            in_tok = (
                usage.get("inputTokens")
                or usage.get("input_tokens")
                or usage.get("prompt_tokens")
                or 0
            )
            out_tok = (
                usage.get("outputTokens")
                or usage.get("output_tokens")
                or usage.get("completion_tokens")
                or 0
            )
            return int(in_tok), int(out_tok), (float(ttft) if ttft is not None else None)
        if "input_tokens" in result or "output_tokens" in result:
            return (
                int(result.get("input_tokens", 0)),
                int(result.get("output_tokens", 0)),
                (float(ttft) if ttft is not None else None),
            )
    usage_attr = getattr(result, "usage", None)
    if usage_attr is not None:
        in_tok = (
            getattr(usage_attr, "input_tokens", None)
            or getattr(usage_attr, "prompt_tokens", None)
            or 0
        )
        out_tok = (
            getattr(usage_attr, "output_tokens", None)
            or getattr(usage_attr, "completion_tokens", None)
            or 0
        )
        return int(in_tok), int(out_tok), None
    return 0, 0, None
