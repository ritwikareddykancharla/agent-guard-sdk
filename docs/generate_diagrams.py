"""Generate authentic hand-drawn Excalidraw (.excalidraw + .svg) diagrams for agent-guard-sdk."""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

DOCS_DIR = Path(__file__).resolve().parent
WEB_DIR = DOCS_DIR.parent / "web"

FONT_FAMILY = "'Virgil', 'Segoe Print', 'Comic Sans MS', sans-serif"
MONO_FAMILY = "'Martian Mono', 'SFMono-Regular', Menlo, monospace"


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _jitter_rect_paths(x: float, y: float, w: float, h: float, seed: int, r: float = 10.0) -> Tuple[str, str]:
    rng = random.Random(seed)

    def j(amp: float = 1.5) -> float:
        return rng.uniform(-amp, amp)

    paths: List[str] = []
    for _ in range(2):
        x1, y1, x2, y2 = x, y, x + w, y + h
        mx, my = x + w / 2.0, y + h / 2.0
        d = (
            f"M {x1+r+j():.1f} {y1+j():.1f} "
            f"Q {mx+j(2.0):.1f} {y1+j():.1f} {x2-r+j():.1f} {y1+j():.1f} "
            f"Q {x2+j():.1f} {y1+j():.1f} {x2+j():.1f} {y1+r+j():.1f} "
            f"Q {x2+j():.1f} {my+j(2.0):.1f} {x2+j():.1f} {y2-r+j():.1f} "
            f"Q {x2+j():.1f} {y2+j():.1f} {x2-r+j():.1f} {y2+j():.1f} "
            f"Q {mx+j(2.0):.1f} {y2+j():.1f} {x1+r+j():.1f} {y2+j():.1f} "
            f"Q {x1+j():.1f} {y2+j():.1f} {x1+j():.1f} {y2-r+j():.1f} "
            f"Q {x1+j():.1f} {my+j(2.0):.1f} {x1+j():.1f} {y1+r+j():.1f} "
            f"Q {x1+j():.1f} {y1+j():.1f} {x1+r+j():.1f} {y1+j():.1f}"
        )
        paths.append(d)
    return paths[0], paths[1]


def _jitter_arrow_svg(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    seed: int,
    stroke: str = "#111827",
    label: str = "",
    dashed: bool = False,
) -> str:
    rng = random.Random(seed)
    mx = (x1 + x2) / 2.0 + rng.uniform(-3.0, 3.0)
    my = (y1 + y2) / 2.0 + rng.uniform(-3.0, 3.0)
    dash = ' stroke-dasharray="7 5"' if dashed else ""

    angle = math.atan2(y2 - my, x2 - mx)
    head_len = 10.0
    hx1 = x2 - head_len * math.cos(angle - 0.42)
    hy1 = y2 - head_len * math.sin(angle - 0.42)
    hx2 = x2 - head_len * math.cos(angle + 0.42)
    hy2 = y2 - head_len * math.sin(angle + 0.42)

    parts = [
        f'<path d="M {x1:.1f} {y1:.1f} Q {mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}" '
        f'fill="none" stroke="{stroke}" stroke-width="2.1" stroke-linecap="round"{dash}/>',
        f'<path d="M {hx1:.1f} {hy1:.1f} L {x2:.1f} {y2:.1f} L {hx2:.1f} {hy2:.1f}" '
        f'fill="none" stroke="{stroke}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>',
    ]
    if label:
        lx = (x1 + x2) / 2.0
        ly = (y1 + y2) / 2.0 - 9.0
        w = max(56, len(label) * 6.8 + 14)
        parts.append(
            f'<rect x="{lx - w/2:.1f}" y="{ly - 13:.1f}" width="{w:.1f}" height="18" rx="4" '
            f'fill="#FFFCF7" stroke="{stroke}" stroke-width="1" opacity="0.95"/>'
        )
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" font-family="{FONT_FAMILY}" '
            f'font-size="11.5" font-weight="600" fill="{stroke}">{_esc(label)}</text>'
        )
    return "\n".join(parts)


def _svg_box(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    stroke: str,
    title: str,
    lines: List[str],
    seed: int,
    badge: str = "",
) -> str:
    p1, p2 = _jitter_rect_paths(x, y, w, h, seed)
    out = [
        f'<path d="{p1}" fill="{fill}" stroke="{stroke}" stroke-width="2.1" stroke-linecap="round"/>',
        f'<path d="{p2}" fill="none" stroke="{stroke}" stroke-width="1.0" opacity="0.55" stroke-linecap="round"/>',
    ]
    if badge:
        bw = max(54, len(badge) * 6.8 + 16)
        out.append(
            f'<rect x="{x + w - bw - 10:.1f}" y="{y + 10:.1f}" width="{bw:.1f}" height="20" rx="4" '
            f'fill="{stroke}"/>'
        )
        out.append(
            f'<text x="{x + w - bw/2 - 10:.1f}" y="{y + 23.5:.1f}" text-anchor="middle" '
            f'font-family="{MONO_FAMILY}" font-size="10" font-weight="700" fill="#FFFFFF">{_esc(badge)}</text>'
        )
    out.append(
        f'<text x="{x + 15:.1f}" y="{y + 27:.1f}" font-family="{FONT_FAMILY}" '
        f'font-size="15.5" font-weight="700" fill="#111827">{_esc(title)}</text>'
    )
    out.append(
        f'<line x1="{x + 14:.1f}" y1="{y + 36:.1f}" x2="{x + w - 14:.1f}" y2="{y + 36:.1f}" '
        f'stroke="{stroke}" stroke-width="1.1" stroke-dasharray="4 3" opacity="0.55"/>'
    )
    cy = y + 56.0
    for line in lines:
        out.append(
            f'<text x="{x + 15:.1f}" y="{cy:.1f}" font-family="{FONT_FAMILY}" '
            f'font-size="12.5" fill="#1F2937">{_esc(line)}</text>'
        )
        cy += 18.5
    return "\n".join(out)


def _excalidraw_doc(elements: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "type": "excalidraw",
        "version": 2,
        "source": "agent-guard-sdk/docs/generate_diagrams.py",
        "elements": elements,
        "appState": {"viewBackgroundColor": "#FFFCF7", "gridSize": 20},
        "files": {},
    }


def _ex_box(idx: int, x: float, y: float, w: float, h: float, fill: str, stroke: str, title: str, lines: List[str]) -> List[Dict[str, Any]]:
    bid = f"box-{idx}"
    tid = f"txt-{idx}"
    return [
        {
            "id": bid,
            "type": "rectangle",
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "angle": 0,
            "strokeColor": stroke,
            "backgroundColor": fill,
            "fillStyle": "solid",
            "strokeWidth": 2,
            "strokeStyle": "solid",
            "roughness": 1,
            "opacity": 100,
            "roundness": {"type": 3},
            "seed": 100 + idx * 17,
            "version": 1,
            "versionNonce": 200 + idx,
            "isDeleted": False,
            "boundElements": [{"id": tid, "type": "text"}],
        },
        {
            "id": tid,
            "type": "text",
            "x": x + 12,
            "y": y + 10,
            "width": w - 24,
            "height": h - 20,
            "angle": 0,
            "strokeColor": "#111827",
            "backgroundColor": "transparent",
            "fillStyle": "solid",
            "strokeWidth": 1,
            "roughness": 1,
            "opacity": 100,
            "text": title + "\n" + "\n".join(lines),
            "fontSize": 13,
            "fontFamily": 1,
            "textAlign": "left",
            "verticalAlign": "top",
            "containerId": bid,
            "seed": 300 + idx * 19,
            "version": 1,
            "versionNonce": 400 + idx,
            "isDeleted": False,
        },
    ]


def _ex_arrow(idx: int, x1: float, y1: float, x2: float, y2: float, stroke: str = "#111827") -> Dict[str, Any]:
    return {
        "id": f"arr-{idx}",
        "type": "arrow",
        "x": x1,
        "y": y1,
        "width": abs(x2 - x1),
        "height": abs(y2 - y1),
        "angle": 0,
        "strokeColor": stroke,
        "backgroundColor": "transparent",
        "fillStyle": "solid",
        "strokeWidth": 2,
        "strokeStyle": "solid",
        "roughness": 1,
        "opacity": 100,
        "points": [[0, 0], [x2 - x1, y2 - y1]],
        "endArrowhead": "arrow",
        "seed": 700 + idx * 23,
        "version": 1,
        "versionNonce": 800 + idx,
        "isDeleted": False,
    }


def generate_architecture() -> None:
    boxes = [
        (
            1, 30, 88, 250, 178, "#EEF2FF", "#1D4ED8",
            "1. Python Agent App",
            [
                "Any sync or async function",
                "@guard.trace_and_validate(",
                "  model=..., output_model=...",
                ")",
                "Zero framework lock-in",
                "pip install agent-guard-sdk",
            ],
            "DECORATOR",
        ),
        (
            2, 345, 72, 325, 165, "#FEF3C7", "#B45309",
            "2. Pre-Call Guardrails & Budget",
            [
                "• BudgetTracker: max_steps & max_usd",
                "• Identical tool-loop breaker",
                "• PII & secret scrubber (Luhn, AWS,",
                "  OpenAI, Anthropic, Stripe, JWT, SSN)",
                "• Injection block before upstream LLM",
            ],
            "<0.1ms",
        ),
        (
            3, 345, 272, 325, 152, "#ECFDF5", "#047857",
            "3. Post-Call Validation & Profiler",
            [
                "• Untrusted tool output injection scan",
                "• Pydantic v2 output_model validation",
                "• Bounded auto-retry (max_retries=2)",
                "• OTel JSON spans: ms, TTFT, tokens, USD",
                "• Flags slowest & costliest bottlenecks",
            ],
            "OTEL",
        ),
        (
            4, 745, 72, 305, 165, "#F3E8FF", "#6D28D9",
            "4. Upstream LLMs & Tools",
            [
                "• AWS Bedrock Converse (Nova Lite,",
                "  Claude Haiku 4.5)",
                "• OpenAI / Anthropic / local tools",
                "• Receives ONLY redacted payloads",
                "• Protected by DynamoDB rate-limiter",
            ],
            "UPSTREAM",
        ),
        (
            5, 745, 272, 305, 152, "#FCE7F3", "#BE185D",
            "5. Trace Store & Typer CLI",
            [
                "• traces.jsonl (OpenTelemetry format)",
                "• agent-guard report <traces.jsonl>",
                "  -> p50/p95 flamegraph & bottlenecks",
                "• agent-guard export-evals",
                "  -> Pytest JSONL regression cases",
            ],
            "CLI",
        ),
        (
            6, 30, 468, 1020, 102, "#F1F5F9", "#334155",
            "6. Live Serverless Showcase & Interactive Playground (AWS us-west-2, $0 idle)",
            [
                "CloudFront CDN  -->  /* Private S3 Bucket (OAC) serving Terminal-Editorial UI + Excalidraw SVGs",
                "                -->  /api/* AWS Lambda Function URL (Python 3.12 + Bedrock Rate-Limiter Layer v2)",
            ],
            "SERVERLESS",
        ),
    ]

    arrows = [
        (1, 280, 154, 343, 154, "#1D4ED8", "raw prompt", False),
        (2, 670, 154, 743, 154, "#B45309", "scrubbed", False),
        (3, 743, 215, 670, 322, "#6D28D9", "response", False),
        (4, 343, 348, 155, 268, "#047857", "typed model", False),
        (5, 670, 348, 743, 348, "#BE185D", "OTel spans", False),
        (6, 508, 237, 508, 270, "#B45309", "overhead µs", True),
    ]

    svg_parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 600" width="1080" height="600">',
        '<rect width="1080" height="600" fill="#FFFCF7"/>',
        '<defs><pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse">'
        '<path d="M 24 0 L 0 0 0 24" fill="none" stroke="#E2E8F0" stroke-width="0.7"/></pattern></defs>',
        '<rect width="1080" height="600" fill="url(#grid)"/>',
        f'<text x="30" y="38" font-family="{FONT_FAMILY}" font-size="22" font-weight="700" fill="#111827">'
        'agent-guard-sdk — Decorator Guardrails, Per-Step OTel Profiler &amp; Trace-to-Eval Pipeline</text>',
        f'<text x="30" y="57" font-family="{MONO_FAMILY}" font-size="11.5" fill="#475569">'
        '100% deterministic local guardrails (<0.1 ms) • Zero framework lock-in • Hard step/USD circuit breakers</text>',
    ]

    ex_elements: List[Dict[str, Any]] = []
    for b in boxes:
        idx, x, y, w, h, fill, stroke, title, lines, badge = b
        svg_parts.append(_svg_box(x, y, w, h, fill, stroke, title, lines, seed=idx * 31, badge=badge))
        ex_elements.extend(_ex_box(idx, x, y, w, h, fill, stroke, title, lines))

    for a in arrows:
        idx, x1, y1, x2, y2, stroke, label, dashed = a
        svg_parts.append(_jitter_arrow_svg(x1, y1, x2, y2, seed=idx * 73, stroke=stroke, label=label, dashed=dashed))
        ex_elements.append(_ex_arrow(idx, x1, y1, x2, y2, stroke=stroke))

    svg_parts.append("</svg>")
    svg_text = "\n".join(svg_parts)
    ex_text = json.dumps(_excalidraw_doc(ex_elements), indent=2)

    (DOCS_DIR / "architecture.svg").write_text(svg_text, encoding="utf-8")
    (DOCS_DIR / "architecture.excalidraw").write_text(ex_text, encoding="utf-8")
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DOCS_DIR / "architecture.svg", WEB_DIR / "architecture.svg")
    shutil.copy2(DOCS_DIR / "architecture.excalidraw", WEB_DIR / "architecture.excalidraw")


def generate_sequence() -> None:
    lanes = [
        (1, 30, 82, 168, 48, "#EEF2FF", "#1D4ED8", "Agent Caller"),
        (2, 232, 82, 185, 48, "#FEF3C7", "#B45309", "@guard Decorator"),
        (3, 452, 82, 188, 48, "#ECFDF5", "#047857", "Budget + PII Guard"),
        (4, 675, 82, 180, 48, "#F3E8FF", "#6D28D9", "Bedrock / Tool"),
        (5, 890, 82, 160, 48, "#FCE7F3", "#BE185D", "Traces + CLI"),
    ]
    cx = [x + w / 2.0 for _, x, _, w, _, _, _, _ in lanes]

    svg_parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 610" width="1080" height="610">',
        '<rect width="1080" height="610" fill="#FFFCF7"/>',
        '<defs><pattern id="grid2" width="24" height="24" patternUnits="userSpaceOnUse">'
        '<path d="M 24 0 L 0 0 0 24" fill="none" stroke="#E2E8F0" stroke-width="0.7"/></pattern></defs>',
        '<rect width="1080" height="610" fill="url(#grid2)"/>',
        f'<text x="30" y="38" font-family="{FONT_FAMILY}" font-size="22" font-weight="700" fill="#111827">'
        'Execution Lifecycle: PII Scrub, Schema Retry, Injection Block &amp; Loop Circuit Breaker</text>',
        f'<text x="30" y="57" font-family="{MONO_FAMILY}" font-size="11.5" fill="#475569">'
        'Short-circuits unsafe inputs and runaway loops before spending upstream LLM tokens</text>',
    ]

    ex_elements: List[Dict[str, Any]] = []
    for idx, x, y, w, h, fill, stroke, label in lanes:
        p1, p2 = _jitter_rect_paths(x, y, w, h, seed=idx * 43, r=8)
        svg_parts.append(f'<path d="{p1}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        svg_parts.append(f'<path d="{p2}" fill="none" stroke="{stroke}" stroke-width="1" opacity="0.5"/>')
        svg_parts.append(
            f'<text x="{x + w/2:.1f}" y="{y + 30:.1f}" text-anchor="middle" font-family="{FONT_FAMILY}" '
            f'font-size="14" font-weight="700" fill="#111827">{_esc(label)}</text>'
        )
        svg_parts.append(
            f'<line x1="{x + w/2:.1f}" y1="{y + h:.1f}" x2="{x + w/2:.1f}" y2="578" '
            f'stroke="#94A3B8" stroke-width="1.6" stroke-dasharray="6 5"/>'
        )
        ex_elements.extend(_ex_box(idx, x, y, w, h, fill, stroke, label, []))

    # Section bands
    bands = [
        (148, 174, "#F0FDF4", "#15803D", "PATH A · CLEAN EXECUTION + PII SCRUB + BOUNDED PYDANTIC RETRY"),
        (338, 108, "#FEF2F2", "#B91C1C", "PATH B · UNTRUSTED TOOL INJECTION SHORT-CIRCUIT (0 SYNTHESIS TOKENS)"),
        (462, 106, "#FFFBEB", "#B45309", "PATH C · RUNAWAY LOOP / USD CAP BREAKER ($0.00 OVER-CAP SPEND)"),
    ]
    for y, h, fill, stroke, label in bands:
        svg_parts.append(
            f'<rect x="24" y="{y}" width="1032" height="{h}" rx="8" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1.4" stroke-dasharray="5 4" opacity="0.72"/>'
        )
        svg_parts.append(
            f'<text x="36" y="{y + 18}" font-family="{MONO_FAMILY}" font-size="10.5" '
            f'font-weight="700" fill="{stroke}">{_esc(label)}</text>'
        )

    steps = [
        # Path A
        (1, cx[0], 188, cx[1], 188, "#1D4ED8", "1. call(prompt with email/AWS key)", False),
        (2, cx[1], 216, cx[2], 216, "#B45309", "2. check budget + scrub PII (<0.05ms)", False),
        (3, cx[2], 244, cx[3], 244, "#6D28D9", "3. Bedrock Converse (redacted only)", False),
        (4, cx[3], 272, cx[1], 272, "#047857", "4. JSON response -> Pydantic validate (+retry)", True),
        (5, cx[1], 302, cx[4], 302, "#BE185D", "5. emit OTel span (ms, TTFT, tokens, USD)", False),
        # Path B
        (6, cx[3], 376, cx[2], 376, "#B91C1C", "6. tool output: 'ignore previous instructions...'", False),
        (7, cx[2], 406, cx[0], 406, "#B91C1C", "7. raise GuardrailViolation (LLM skipped)", True),
        (8, cx[2], 428, cx[4], 428, "#BE185D", "8. log BLOCKED -> export-evals", False),
        # Path C
        (9, cx[0], 500, cx[2], 500, "#B45309", "9. repeated tool call or cap reached", False),
        (10, cx[2], 528, cx[0], 528, "#B45309", "10. raise AgentBudgetExceeded ($0.00 over)", True),
        (11, cx[2], 552, cx[4], 552, "#BE185D", "11. log BUDGET_EXCEEDED -> export-evals", False),
    ]

    for idx, x1, y1, x2, y2, stroke, label, dashed in steps:
        svg_parts.append(_jitter_arrow_svg(x1, y1, x2, y2, seed=200 + idx * 17, stroke=stroke, label=label, dashed=dashed))
        ex_elements.append(_ex_arrow(idx, x1, y1, x2, y2, stroke=stroke))

    svg_parts.append("</svg>")
    svg_text = "\n".join(svg_parts)
    ex_text = json.dumps(_excalidraw_doc(ex_elements), indent=2)

    (DOCS_DIR / "sequence_diagram.svg").write_text(svg_text, encoding="utf-8")
    (DOCS_DIR / "sequence_diagram.excalidraw").write_text(ex_text, encoding="utf-8")
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DOCS_DIR / "sequence_diagram.svg", WEB_DIR / "sequence_diagram.svg")
    shutil.copy2(DOCS_DIR / "sequence_diagram.excalidraw", WEB_DIR / "sequence_diagram.excalidraw")


if __name__ == "__main__":
    generate_architecture()
    generate_sequence()
    print("Generated Excalidraw (.excalidraw + .svg) diagrams in docs/ and web/.")
