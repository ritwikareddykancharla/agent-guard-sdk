"""FastAPI local development server serving the interactive showcase UI and /api/* routes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from agent_guard import __version__
from backend.app.service import (
    CLAUDE_HAIKU_MODEL,
    NOVA_LITE_MODEL,
    get_benchmark_results,
    get_exported_eval_cases,
    get_live_report,
    run_guard_test,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WEB_DIR = REPO_ROOT / "web"

app = FastAPI(title="agent-guard-sdk Showcase API", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "agent-guard-sdk",
        "version": __version__,
        "runtime": "fastapi_local",
        "aws_region": os.getenv("AWS_REGION", "us-west-2"),
        "models": {
            "fast": NOVA_LITE_MODEL,
            "reasoning": CLAUDE_HAIKU_MODEL,
        },
        "rate_limit_guard_enabled": os.getenv("PORTFOLIO_RATE_LIMIT_ENABLED", "0") == "1",
    }


@app.get("/api/benchmark")
def benchmark() -> Dict[str, Any]:
    data = get_benchmark_results()
    if "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return data


@app.get("/api/report")
def report() -> Dict[str, Any]:
    data = get_live_report()
    if "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return data


@app.get("/api/export-evals")
def export_evals() -> Dict[str, Any]:
    return get_exported_eval_cases()


@app.post("/api/guard-test")
def guard_test(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return run_guard_test(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/{asset_name}")
def static_asset(asset_name: str) -> FileResponse:
    allowed = {"architecture.svg", "sequence_diagram.svg", "architecture.excalidraw", "sequence_diagram.excalidraw"}
    if asset_name not in allowed:
        raise HTTPException(status_code=404, detail="Not found")
    target = WEB_DIR / asset_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Asset missing")
    return FileResponse(target)
