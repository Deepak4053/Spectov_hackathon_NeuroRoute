"""Visual helpers: the live route graph (inline SVG) and small HTML badges."""
from __future__ import annotations

from html import escape

TIER_COLORS = {
    "tool": "#10b981",
    "easy": "#0ea5e9",
    "moderate": "#6366f1",
    "hard": "#a855f7",
    "high-risk": "#ef4444",
    "fixed": "#64748b",
}
TIER_LABELS = {"tool": "TOOL", "easy": "EASY", "moderate": "MODERATE", "hard": "HARD", "high-risk": "HIGH-RISK", "fixed": "FIXED"}
STATUS_STYLE = {
    "answered": ("#10b981", "Answered with confidence"),
    "low_confidence": ("#f59e0b", "Low confidence · needs human review"),
    "abstained": ("#0ea5e9", "Not in the documents · abstained"),
    "error": ("#ef4444", "Error"),
}

# node id -> (label, column x, row, colour)
_NODES = {
    "input": ("Input", 62, 0, "#64748b"),
    "estimator": ("Estimator", 188, 0, "#64748b"),
    "retrieve": ("Retrieve", 322, 0, "#14b8a6"),
    "calculator": ("Local tool", 462, 1, "#10b981"),
    "small": ("Small model", 462, 0, "#0ea5e9"),
    "large": ("Large model", 602, 0, "#6366f1"),
    "revise": ("Revise", 602, 1, "#6366f1"),
    "verify": ("Verifier", 742, 0, "#a855f7"),
    "confidence": ("Confidence", 882, 0, "#64748b"),
    "output": ("Output", 1008, 0, "#64748b"),
}
_W, _H = 104, 46
_ROW_Y = {0: 52, 1: 138}
_KIND_TO_NODE = {"estimate": "estimator", "retrieve": "retrieve", "calculator": "calculator", "verify": "verify", "revise": "revise"}


def _node_for_step(step: dict) -> str | None:
    kind = step.get("kind")
    if kind == "generate":
        return step.get("role")
    return _KIND_TO_NODE.get(kind)


def route_svg(trace: dict) -> str:
    """Render which nodes actually ran, in order, with latency/call counts and escalation arrows.

    Only static labels and numbers go into the SVG (never user text or model output), so it is safe to embed.
    """
    steps = trace.get("steps", [])
    stats: dict[str, dict] = {}
    sequence = ["input"]
    for step in steps:
        node = _node_for_step(step)
        if node not in _NODES:
            continue
        info = stats.setdefault(node, {"calls": 0, "latency": 0.0, "failed": False})
        info["calls"] += 1
        info["latency"] += step.get("latency_s", 0.0) or 0.0
        info["failed"] = info["failed"] or not step.get("ok", True)
        sequence.append(node)
    sequence += ["confidence", "output"]
    stats["input"] = {"calls": 1, "latency": 0.0, "failed": False}
    stats["confidence"] = {"calls": 1, "latency": 0.0, "failed": False}
    stats["output"] = {"calls": 1, "latency": 0.0, "failed": False}

    edges: list[tuple[str, str, bool]] = []
    seen: set[tuple[str, str]] = set()
    model_nodes = {"small", "large", "revise"}
    for prev, nxt in zip(sequence, sequence[1:]):
        if prev == nxt or (prev, nxt) in seen:
            continue
        seen.add((prev, nxt))
        escalated = nxt in model_nodes and prev in model_nodes | {"verify"}
        edges.append((prev, nxt, escalated))

    # Keep the architecture overview in its own tab. The execution graph contains
    # only visited components, with repeated calls shown on the same node.
    columns = sorted({_NODES[node][1] for node in stats})
    layout = {}
    for node in stats:
        label, column, row, colour = _NODES[node]
        shares_column = any(other != node and _NODES[other][1] == column for other in stats)
        layout[node] = (label, 62 + columns.index(column) * 145, row if shares_column else 0, colour)
    width = 124 + (len(columns) - 1) * 145
    height = 243 if any(row for _, _, row, _ in layout.values()) else 180
    parts = [
        f'<svg viewBox="0 -28 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-label="Route graph showing which components ran" style="width:100%;height:auto;max-width:1070px">'
        "<style>svg{color:#1f2937;font-family:system-ui,-apple-system,'Segoe UI',sans-serif}"
        "@media (prefers-color-scheme:dark){svg{color:#e5e7eb}}</style>"
    ]
    # edges first (under nodes)
    for src, dst, escalated in edges:
        colour = "#f97316" if escalated else "#6366f1"
        _, sxn, srow, _ = layout[src]
        _, dxn, drow, _ = layout[dst]
        sx, sy = sxn + _W / 2, _ROW_Y[srow] + _H / 2
        dx, dy = dxn - _W / 2, _ROW_Y[drow] + _H / 2
        skipped_between = srow == drow and any(
            row == srow and sxn < x < dxn for _, x, row, _ in layout.values()
        )
        if skipped_between:  # arc over the nodes that were skipped instead of drawing through them
            x1, y1, x2, y2 = sxn, _ROW_Y[srow], dxn, _ROW_Y[drow]
            path = f"M{x1:.0f},{y1:.0f} C{x1:.0f},{y1 - 82:.0f} {x2:.0f},{y2 - 82:.0f} {x2:.0f},{y2 - 2:.0f}"
            arrow = f"{x2:.0f},{y2:.0f} {x2 - 5:.0f},{y2 - 9:.0f} {x2 + 5:.0f},{y2 - 9:.0f}"
            lx, ly = (x1 + x2) / 2, y1 - 66
        elif dx >= sx:
            mid = (sx + dx) / 2
            path = f"M{sx:.0f},{sy:.0f} C{mid:.0f},{sy:.0f} {mid:.0f},{dy:.0f} {dx - 2:.0f},{dy:.0f}"
            arrow = f"{dx:.0f},{dy:.0f} {dx - 9:.0f},{dy - 5:.0f} {dx - 9:.0f},{dy + 5:.0f}"
            lx, ly = mid, _ROW_Y[0] - 8
        else:  # backwards hop (e.g. verifier -> large): loop underneath
            x1, y1 = sxn, _ROW_Y[srow] + _H
            x2, y2 = dxn, _ROW_Y[drow] + _H
            depth = max(y1, y2) + 42
            path = f"M{x1:.0f},{y1:.0f} C{x1:.0f},{depth:.0f} {x2:.0f},{depth:.0f} {x2:.0f},{y2 + 2:.0f}"
            arrow = f"{x2:.0f},{y2:.0f} {x2 - 5:.0f},{y2 + 9:.0f} {x2 + 5:.0f},{y2 + 9:.0f}"
            lx, ly = (x1 + x2) / 2, depth - 4
        parts.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="2.2" stroke-linecap="round"/>')
        parts.append(f'<polygon points="{arrow}" fill="{colour}"/>')
        if escalated:
            parts.append(
                f'<text x="{lx:.0f}" y="{ly:.0f}" text-anchor="middle" font-size="12" font-weight="700" fill="{colour}">▼ escalate</text>'
            )
    # nodes
    for node, (label, x, row, colour) in layout.items():
        y = _ROW_Y[row]
        info = stats[node]
        stroke = "#ef4444" if info["failed"] else colour
        sub = ""
        if node in {"small", "large", "revise", "verify"}:
            sub = f"{info['calls']}× · {info['latency']:.2f}s"
        if info["failed"]:
            sub += " ⚠"
        parts.append(
            f'<g><rect x="{x - _W / 2}" y="{y}" width="{_W}" height="{_H}" rx="10" fill="{colour}26" '
            f'stroke="{stroke}" stroke-width="2"/>'
            f'<text x="{x}" y="{y + 20}" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">{escape(label)}</text>'
            f'<text x="{x}" y="{y + 36}" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.7">{escape(sub)}</text></g>'
        )
    parts.append("</svg>")
    return "".join(parts)


def tier_badge(tier: str) -> str:
    colour = TIER_COLORS.get(tier, "#64748b")
    label = TIER_LABELS.get(tier, tier.upper() or "—")
    return (
        f'<span style="background:{colour}22;color:{colour};border:1px solid {colour}66;padding:3px 12px;'
        f'border-radius:999px;font-weight:700;font-size:0.85rem;letter-spacing:0.04em">{escape(label)}</span>'
    )


def status_badge(status: str) -> str:
    colour, text = STATUS_STYLE.get(status, ("#64748b", status))
    return (
        f'<span style="background:{colour}22;color:{colour};border:1px solid {colour}66;padding:3px 12px;'
        f'border-radius:999px;font-weight:600;font-size:0.85rem">{escape(text)}</span>'
    )


def confidence_gauge(value: float | None, threshold: float | None = None) -> str:
    if value is None:
        return '<div style="opacity:.6">n/a</div>'
    colour = "#10b981" if threshold is None or value >= threshold else "#f59e0b"
    marker = ""
    if threshold is not None:
        marker = f'<div style="position:absolute;left:{threshold * 100:.0f}%;top:-3px;bottom:-3px;width:2px;background:currentColor;opacity:.55" title="stop threshold"></div>'
    return (
        '<div style="position:relative;height:12px;border-radius:999px;background:rgba(128,128,128,.22);margin:6px 0 2px">'
        f'<div style="width:{value * 100:.0f}%;height:100%;border-radius:999px;background:{colour}"></div>{marker}</div>'
        f'<div style="font-size:.8rem;opacity:.7">{value:.2f}'
        + (f" · stop threshold {threshold:.2f}" if threshold is not None else "")
        + "</div>"
    )


ARCHITECTURE_DOT = """
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#6366f1", fillcolor="#6366f122", fontcolor="#6366f1"];
  edge [color="#6366f1", fontname="Helvetica", fontsize=10, fontcolor="#f97316"];
  Input -> Estimator;
  Estimator -> Calculator [label="plain arithmetic"];
  Estimator -> Retrieve [label="docs relevant"];
  Estimator -> Small [label="easy / moderate"];
  Estimator -> Large [label="hard / high-risk"];
  Retrieve -> Small; Retrieve -> Large;
  Retrieve -> Calculator [label="supported calculation or rule"];
  Small -> Confidence; Large -> Confidence; Calculator -> Output;
  Confidence -> Output [label="confident"];
  Confidence -> Verifier [label="doubt / high-risk"];
  Verifier -> Confidence [label="verdict"];
  Confidence -> Large [label="escalate", style=dashed];
  Confidence -> Revise [label="escalate", style=dashed];
  Revise -> Confidence;
  Small [fillcolor="#0ea5e922", color="#0ea5e9", fontcolor="#0ea5e9"];
  Verifier [fillcolor="#a855f722", color="#a855f7", fontcolor="#a855f7"];
  Retrieve [fillcolor="#14b8a622", color="#14b8a6", fontcolor="#14b8a6"];
  Calculator [fillcolor="#10b98122", color="#10b981", fontcolor="#10b981"];
}
"""
