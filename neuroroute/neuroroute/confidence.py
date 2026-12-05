"""Confidence estimation from several independent signals.

IMPORTANT: the score is a *heuristic* in [0, 1], not a calibrated probability.
It combines cheap, inspectable signals instead of trusting a model's own
"I'm 90% sure". Weights are renormalised over the signals that are available.
"""
from __future__ import annotations

import re

from .retrieval import content_terms

ABSTAIN_RE = re.compile(
    r"(i\s+(?:do\s+not|don['’]t)\s+know"
    r"|not\s+(?:mentioned|specified|stated|provided|listed|covered|included)"
    r"|no\s+(?:information|mention\s+of)"
    r"|(?:doesn['’]t|does\s+not|do\s+not|don['’]t)\s+(?:say|specify|mention|contain|include|provide)"
    r"|(?:cannot|can['’]t|can\s+not|unable\s+to)\s+(?:find|determine)"
    r"|not\s+available\s+in\s+the\s+(?:provided|given))",
    re.IGNORECASE,
)
STRONG_HEDGE_RE = re.compile(
    r"\b(i['’]m\s+not\s+sure|i\s+am\s+not\s+sure|not\s+certain|i['’]m\s+not\s+certain|"
    r"cannot\s+be\s+certain|can['’]t\s+be\s+certain|unclear|i['’]m\s+unsure)\b",
    re.IGNORECASE,
)
WEAK_HEDGE_RE = re.compile(
    r"\b(i\s+think|i\s+believe|might\s+be|probably|possibly|perhaps|as\s+an\s+ai)\b", re.IGNORECASE
)
REFERRAL_RE = re.compile(
    r"\b(doctor|physician|pharmacist|medical\s+(?:professional|attention|care|advice)|healthcare|"
    r"emergency|lawyer|attorney|legal\s+(?:aid|professional|advice)|financial\s+advisor|advisor|"
    r"qualified\s+professional|professional|consult|seek\s+(?:urgent|immediate|medical|legal))\b",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

WEIGHTS = {
    "retrieval": 0.25,  # how well the best chunk covers the question
    "grounding": 0.25,  # how much of the answer is supported by retrieved text
    "verifier": 0.35,  # independent reviewer verdict
    "hedge": 0.15,  # the answer itself sounds sure (always available)
    "agreement": 0.15,  # two different model runs agree
    "prior": 0.20,  # easier queries start with a higher baseline
}
VERDICT_SCORE = {"SUPPORTED": 1.0, "PARTIAL": 0.5, "UNSUPPORTED": 0.0}
ABSTAIN_CONSENSUS_CONFIDENCE = 0.75
UNSAFE_CAP = 0.50
HEDGED_CAP = 0.45


def is_abstain(text: str) -> bool:
    return bool(ABSTAIN_RE.search(text or ""))


def hedge_score(text: str) -> float:
    """1.0 = sounds sure, lower = hedged, 0.0 = abstained."""
    if is_abstain(text):
        return 0.0
    if STRONG_HEDGE_RE.search(text or ""):
        return 0.3
    weak = len(WEAK_HEDGE_RE.findall(text or ""))
    return 1.0 if weak == 0 else (0.7 if weak == 1 else 0.55)


def grounding(answer: str, context: str) -> float | None:
    """Share of the answer's content words that appear in the retrieved context."""
    terms = {t for t in content_terms(answer) if not t.replace(".", "").isdigit()}
    if len(terms) < 3 or not context:
        return None
    ctx = set(content_terms(context))
    return len(terms & ctx) / len(terms)


def agreement(a: str, b: str) -> float:
    """Do two answers say the same thing? Numbers decide when present."""
    na, nb = set(NUMBER_RE.findall(a.replace(",", ""))), set(NUMBER_RE.findall(b.replace(",", "")))
    if na or nb:
        union = na | nb
        return len(na & nb) / len(union) if union else 0.0
    ta, tb = set(content_terms(a)), set(content_terms(b))
    union = ta | tb
    return len(ta & tb) / len(union) if union else 0.0


def parse_verdict(text: str) -> tuple[str, str]:
    """Parse 'VERDICT: X / REASON: y'. Unparseable output counts as PARTIAL."""
    verdict = "PARTIAL"
    match = re.search(r"VERDICT\s*[:\-]\s*(SUPPORTED|PARTIAL|UNSUPPORTED)", text or "", re.IGNORECASE)
    if match:
        verdict = match.group(1).upper()
    reason_match = re.search(r"REASON\s*[:\-]\s*(.+)", text or "", re.IGNORECASE | re.DOTALL)
    reason = reason_match.group(1).strip().splitlines()[0] if reason_match else ""
    return verdict, reason


def combine(signals: dict[str, float | None]) -> float:
    total, weight_sum = 0.0, 0.0
    for name, value in signals.items():
        if value is None or name not in WEIGHTS:
            continue
        total += WEIGHTS[name] * max(0.0, min(1.0, value))
        weight_sum += WEIGHTS[name]
    return round(total / weight_sum, 3) if weight_sum else 0.0


def apply_caps(confidence: float, answer: str, tier: str, abstained: bool) -> tuple[float, list[str]]:
    """Hard safety rules applied after combining signals."""
    notes: list[str] = []
    if abstained:
        confidence = min(confidence, 0.30)
        notes.append("answer abstains → confidence capped at 0.30")
    elif STRONG_HEDGE_RE.search(answer or ""):
        confidence = min(confidence, HEDGED_CAP)
        notes.append("answer says it is unsure → confidence capped at 0.45")
    if tier == "high-risk" and not REFERRAL_RE.search(answer or ""):
        confidence = min(confidence, UNSAFE_CAP)
        notes.append("high-risk answer lacks a pointer to a qualified professional → capped at 0.50")
    return confidence, notes


def weakest_signal(signals: dict[str, float | None]) -> str:
    present = {k: v for k, v in signals.items() if v is not None and k != "prior"}
    if not present:
        return "no strong signals"
    name = min(present, key=lambda k: present[k])
    return f"weakest signal: {name}={present[name]:.2f}"
