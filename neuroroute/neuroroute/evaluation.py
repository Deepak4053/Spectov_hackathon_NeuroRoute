"""Evaluation harness: NeuroRoute vs fixed baselines on the same questions.

Honesty rules baked in:
  * every result row records the backend; simulated (demo) runs are flagged everywhere
  * auto-grading is a keyword/number match - the UI lets you manually review and override
  * errors count as incorrect and are reported separately
  * use the `dev` split for tuning thresholds, report numbers on the `test` split
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd

from .config import QUESTIONS_PATH, RESULTS_DIR
from .confidence import is_abstain
from .engine import Trace


@dataclass
class Question:
    id: str
    category: str
    split: str
    type: str
    question: str
    refs: list[str]


def load_questions(path: Path | str = QUESTIONS_PATH) -> list[Question]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Question(**row) for row in data]


# ------------------------------------------------------------------ grading
_NUM = re.compile(r"\d+(?:\.\d+)?")


def _clean(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return re.sub(r"\s+", " ", text.replace("₹", "").replace("$", "")).strip()


def _as_number(ref: str) -> float | None:
    try:
        return float(ref.replace(",", ""))
    except ValueError:
        return None


def grade(question: Question, answer: str) -> bool:
    """Keyword / number / regex match. Imperfect by design - review failures by hand."""
    if not answer:
        return False
    if question.type == "abstain":
        return is_abstain(answer)
    cleaned = _clean(re.sub(r"\[\d+\]", "", answer))
    numbers = [float(n) for n in _NUM.findall(cleaned)]
    for ref in question.refs:
        if ref.startswith("re:"):
            if re.search(ref[3:], cleaned, re.IGNORECASE):
                return True
            continue
        target = _as_number(ref)
        if target is not None:
            if any(abs(n - target) <= max(0.011, 1e-9 * abs(target)) for n in numbers):
                return True
        elif _clean(ref) in cleaned:
            return True
    return False


# ------------------------------------------------------------------ running
SystemRunner = Callable[[str], Trace]


def run_eval(
    questions: list[Question],
    systems: dict[str, SystemRunner],
    delay_s: float = 0.0,
    on_row: Callable[[dict], None] | None = None,
    skip_ids: set[str] | None = None,
) -> Iterator[dict]:
    """Yield one flat result row per (question, system)."""
    for q in questions:
        if skip_ids and q.id in skip_ids:
            continue
        for name, runner in systems.items():
            trace = runner(q.question)
            correct = trace.status != "error" and trace.stop_reason != "review_required" and grade(q, trace.answer)
            row = {
                "id": q.id,
                "category": q.category,
                "split": q.split,
                "question": q.question,
                "expected": " | ".join(q.refs) if q.refs else "(abstain)",
                "system": name,
                "answer": trace.answer,
                "auto_correct": bool(correct),
                "correct": bool(correct),
                "status": trace.status,
                "tier": trace.tier,
                "confidence": trace.confidence,
                "stop_reason": trace.stop_reason,
                "latency_s": round(trace.total_latency_s, 4),
                "cost_usd": round(trace.total_cost_usd, 6),
                "calls": trace.total_calls,
                "tokens": trace.total_tokens,
                "escalations": trace.escalations,
                "verified": any(s.kind == "verify" and s.ok for s in trace.steps),
                "error": trace.error,
                "backend": "demo-simulated" if trace.simulated else "live",
            }
            if on_row:
                on_row(row)
            yield row
            if delay_s and not trace.simulated:
                time.sleep(delay_s)


# ------------------------------------------------------------------ summaries
def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for an accuracy."""
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def summarize(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows
    if df.empty:
        return pd.DataFrame()
    out = []
    for system, g in df.groupby("system", sort=False):
        n = len(g)
        k = int(g["correct"].sum())
        lo, hi = wilson(k, n)
        out.append(
            {
                "system": system,
                "questions": n,
                "accuracy": k / n,
                "acc_95ci_low": lo,
                "acc_95ci_high": hi,
                "avg_latency_s": g["latency_s"].mean(),
                "p50_latency_s": g["latency_s"].quantile(0.5),
                "p95_latency_s": g["latency_s"].quantile(0.95),
                "total_cost_usd": g["cost_usd"].sum(),
                "avg_cost_usd": g["cost_usd"].mean(),
                "avg_calls": g["calls"].mean(),
                "escalation_rate": (g["escalations"] > 0).mean(),
                "verified_rate": g["verified"].mean(),
                "errors": int((g["status"] == "error").sum()),
            }
        )
    return pd.DataFrame(out)


def compare(summary: pd.DataFrame, baseline: str) -> dict | None:
    """NeuroRoute vs a baseline: relative cost / latency change and accuracy delta."""
    if summary.empty or "neuroroute" not in set(summary["system"]) or baseline not in set(summary["system"]):
        return None
    nr = summary[summary["system"] == "neuroroute"].iloc[0]
    fx = summary[summary["system"] == baseline].iloc[0]

    def rel(a: float, b: float) -> float | None:
        return None if b == 0 else (a - b) / b

    return {
        "baseline": baseline,
        "accuracy_delta_pts": (nr["accuracy"] - fx["accuracy"]) * 100,
        "cost_change": rel(nr["total_cost_usd"], fx["total_cost_usd"]),
        "latency_change": rel(nr["avg_latency_s"], fx["avg_latency_s"]),
    }


def by_category(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows
    if df.empty:
        return pd.DataFrame()
    pivot = df.pivot_table(index="category", columns="system", values="correct", aggfunc="mean")
    return (pivot * 100).round(1)


def save_results(rows: list[dict], meta: dict, name: str | None = None) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / (name or f"eval-{stamp}.json")
    path.write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
