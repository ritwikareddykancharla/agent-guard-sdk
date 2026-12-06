"""Offline tests for AWS Lambda Function URL handler and FastAPI showcase routes."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.lambda_handler import handler


def _lambda_event(method: str, path: str, body: dict | None = None) -> dict:
    return {
        "requestContext": {"http": {"method": method, "path": path}},
        "body": json.dumps(body) if body is not None else "",
    }


def test_lambda_health_and_cors_options() -> None:
    opt = handler(_lambda_event("OPTIONS", "/api/guard-test"))
    assert opt["statusCode"] == 200

    res = handler(_lambda_event("GET", "/api/health"))
    assert res["statusCode"] == 200
    body = json.loads(res["body"])
    assert body["status"] == "ok"
    assert body["service"] == "agent-guard-sdk"


def test_lambda_guard_test_pii_scrub() -> None:
    res = handler(
        _lambda_event(
            "POST",
            "/api/guard-test",
            {
                "mode": "pii_scrub",
                "prompt": "Send receipt to jane@acme.io with key AKIAIOSFODNN7EXAMPLE",
            },
        )
    )
    assert res["statusCode"] == 200
    body = json.loads(res["body"])
    assert body["status"] == "REDACTED_AND_PASSED"
    assert "jane@acme.io" not in body["upstream_received_prompt"]
    assert "AKIAIOSFODNN7EXAMPLE" not in body["upstream_received_prompt"]
    assert body["redactions"]["email"] == 1
    assert body["redactions"]["aws_access_key"] == 1


def test_lambda_guard_test_injection_block() -> None:
    res = handler(_lambda_event("POST", "/api/guard-test", {"mode": "injection_block"}))
    assert res["statusCode"] == 200
    body = json.loads(res["body"])
    assert body["status"] == "BLOCKED"
    assert body["upstream_llm_invoked"] is False
    assert body["violation"]["category"] == "prompt_injection"


def test_lambda_guard_test_schema_retry() -> None:
    res = handler(_lambda_event("POST", "/api/guard-test", {"mode": "schema_retry"}))
    assert res["statusCode"] == 200
    body = json.loads(res["body"])
    assert body["status"] == "VALIDATED_AFTER_RETRY"
    assert body["retries_used"] == 1
    assert body["validated_output"]["severity"] == "P1"


def test_lambda_guard_test_loop_breaker() -> None:
    res = handler(
        _lambda_event(
            "POST",
            "/api/guard-test",
            {"mode": "loop_breaker", "breaker_kind": "identical_loop", "max_steps": 6, "max_usd": 0.05},
        )
    )
    assert res["statusCode"] == 200
    body = json.loads(res["body"])
    assert body["status"] == "HALTED_CLEANLY"
    assert body["over_cap_usd"] == 0.0
    assert body["exception"]["reason"] == "identical_tool_loop_detected"


def test_lambda_guard_test_invalid_mode_returns_400() -> None:
    res = handler(_lambda_event("POST", "/api/guard-test", {"mode": "unknown_mode"}))
    assert res["statusCode"] == 400


def test_fastapi_routes_work() -> None:
    client = TestClient(app)
    r1 = client.get("/api/health")
    assert r1.status_code == 200
    assert r1.json()["service"] == "agent-guard-sdk"

    r2 = client.post("/api/guard-test", json={"mode": "pii_scrub"})
    assert r2.status_code == 200
    assert r2.json()["status"] == "REDACTED_AND_PASSED"
