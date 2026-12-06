"""AWS Lambda Function URL entrypoint for CloudFront /api/* origin.

Executes real `agent_guard` SDK primitives (PII scrubber, prompt injection blocker,
schema retry loop, and budget/loop circuit breaker) and serves verified benchmark
artifacts. Protected in production by the universal portfolio Bedrock rate-limiter layer.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Dict

from agent_guard import __version__
from backend.app.service import (
    CLAUDE_HAIKU_MODEL,
    NOVA_LITE_MODEL,
    get_benchmark_results,
    get_exported_eval_cases,
    get_live_report,
    run_guard_test,
)

CORS_HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type,Authorization",
    "Cache-Control": "no-store",
}


def _response(status: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": status,
        "headers": CORS_HEADERS,
        "body": json.dumps(payload),
    }


def _parse_body(event: Dict[str, Any]) -> Dict[str, Any]:
    raw = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode("utf-8")
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def handler(event: Dict[str, Any], _context: Any = None) -> Dict[str, Any]:
    http_ctx = event.get("requestContext", {}).get("http", {})
    method = (http_ctx.get("method") or event.get("httpMethod") or "GET").upper()
    path = (
        http_ctx.get("path")
        or event.get("rawPath")
        or event.get("path")
        or "/api/health"
    ).rstrip("/")

    if method == "OPTIONS":
        return _response(200, {"ok": True})

    if path in ("/api/health", "/healthz") and method == "GET":
        return _response(
            200,
            {
                "status": "ok",
                "service": "agent-guard-sdk",
                "version": __version__,
                "runtime": "aws_lambda_function_url",
                "aws_region": os.getenv("AWS_REGION", "us-west-2"),
                "models": {
                    "fast": NOVA_LITE_MODEL,
                    "reasoning": CLAUDE_HAIKU_MODEL,
                },
                "rate_limit_guard_enabled": os.getenv("PORTFOLIO_RATE_LIMIT_ENABLED", "0") == "1",
            },
        )

    if path == "/api/benchmark" and method == "GET":
        data = get_benchmark_results()
        if "error" in data:
            return _response(404, data)
        return _response(200, data)

    if path == "/api/report" and method == "GET":
        data = get_live_report()
        if "error" in data:
            return _response(404, data)
        return _response(200, data)

    if path == "/api/export-evals" and method == "GET":
        return _response(200, get_exported_eval_cases())

    if path == "/api/guard-test" and method == "POST":
        body = _parse_body(event)
        try:
            result = run_guard_test(body)
            return _response(200, result)
        except ValueError as exc:
            return _response(400, {"error": str(exc)})
        except Exception as exc:
            return _response(500, {"error": f"Guard test execution failed: {exc}"})

    return _response(404, {"error": f"Route not found: {method} {path}"})
