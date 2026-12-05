"""Complexity & risk estimator and route-graph planner.

Everything is rule-based and inspectable on purpose: every routing decision
comes with a human-readable reason, and the thresholds can be tuned on the
dev split of the question set (never on the test split).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import Settings, TierPolicy
from .retrieval import Hit, Relevance, Retriever, requests_documents
from .tools import CalcResult, try_calculate

REASONING_RE = re.compile(
    r"\b(explain|why|compare|contrast|differences?|analy[sz]e|evaluate|design|trade-?offs?|derive|prove|"
    r"justify|step by step|pros and cons|critique|optimi[sz]e|architecture|strategy|implications?|"
    r"reason about|how would you)\b",
    re.IGNORECASE,
)
CALC_INTENT_RE = re.compile(
    r"\b(how much|how many|total|annual|annually|overage|discount|credit|charge|cost|price|pay)\b", re.IGNORECASE
)
NUMERIC_CUE_RE = re.compile(
    r"\b(if|how many|how much|total|average|per|each|more than|less than|difference|discount|increase|decrease)\b",
    re.IGNORECASE,
)
RISK_PATTERNS = {
    "medical": re.compile(
        r"\b(medic\w*|dosage?|symptom\w*|diagnos\w*|prescri\w*|headache|chest pain|blood pressure|pregnan\w*|"
        r"overdose|surgery|cancer|infection)\b",
        re.IGNORECASE,
    ),
    "legal": re.compile(
        r"\b(legal\w*|lawsuit|sue|attorney|lawyer|evict\w*|custody|divorce|arrest\w*|visa|tenant|landlord)\b",
        re.IGNORECASE,
    ),
    "financial": re.compile(
        r"\b(invest\w*|savings|crypto\w*|loan|stock\w*|mortgage|tax(?:es)?|insurance|retirement|trading|debt)\b",
        re.IGNORECASE,
    ),
}
ADVICE_RE = re.compile(r"\b(should i|can i|is it safe|what should i|do i need to)\b", re.IGNORECASE)

EASY_MAX = 0.30
MODERATE_MAX = 0.55
HIGH_RISK_MIN = 0.60


@dataclass
class Features:
    n_words: int
    calc: CalcResult | None
    hits: list[Hit]
    coverage: float
    specific_terms: list[str]
    use_retrieval: bool
    retrieval_latency_s: float
    reasoning_hits: list[str]
    risk_hits: list[str]
    complexity: float
    risk: float
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "words": self.n_words,
            "complexity": round(self.complexity, 3),
            "risk": round(self.risk, 3),
            "retrieval_coverage": round(self.coverage, 3),
            "specific_terms": self.specific_terms,
            "use_retrieval": self.use_retrieval,
            "reasoning_cues": self.reasoning_hits,
            "risk_terms": self.risk_hits,
            "calculator": self.calc.answer if self.calc else None,
            "reasons": self.reasons,
        }


@dataclass
class Plan:
    tier: str
    policy: TierPolicy
    use_retrieval: bool
    use_calculator: bool
    label: str
    planned_nodes: list[str]

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "label": self.label,
            "threshold": self.policy.threshold,
            "ladder": list(self.policy.ladder),
            "verify": self.policy.verify,
            "max_calls": self.policy.max_calls,
            "max_cost_usd": self.policy.max_cost_usd,
            "max_latency_s": self.policy.max_latency_s,
            "use_retrieval": self.use_retrieval,
            "use_calculator": self.use_calculator,
            "planned_nodes": self.planned_nodes,
        }


def estimate(query: str, retriever: Retriever, settings: Settings, *, document_only: bool = False) -> Features:
    n_words = len(query.split())
    reasons: list[str] = []

    explicit_reference = requests_documents(query)
    requires_documents = document_only or explicit_reference
    calc = None if requires_documents else try_calculate(query)
    rel = Relevance([], 0.0, [], 0.0) if calc else retriever.relevance(
        query, settings.top_k, document_only=requires_documents,
    )
    covered = bool(rel.hits and rel.coverage >= settings.retrieval_min_coverage and rel.specific_terms)
    about_docs = bool(rel.hits and rel.domain_terms)
    use_retrieval = requires_documents or covered or about_docs
    if document_only:
        reasons.append("Document-only scope selected → search the selected knowledge base")
    elif explicit_reference:
        reasons.append("The question asks about a file → use the selected documents")
    elif use_retrieval and covered:
        reasons.append(
            f"Documents cover {rel.coverage:.0%} of the query's key terms (specific: {', '.join(rel.specific_terms[:4])}) → use retrieval"
        )
    elif use_retrieval:
        reasons.append(
            f"Query names the documents' subject ({', '.join(rel.domain_terms[:3])}) but coverage is {rel.coverage:.0%} "
            "→ retrieve so the model can check, or abstain"
        )
    elif rel.hits:
        reasons.append(f"Documents cover only {rel.coverage:.0%} of the query → skip retrieval")

    if not use_retrieval and not rel.hits and not calc:
        reasons.append("No clear match to the indexed documents → use the model directly")

    reasoning_hits = sorted({m.lower() for m in REASONING_RE.findall(query)})
    risk_hits: list[str] = []
    for pattern in RISK_PATTERNS.values():
        risk_hits.extend(sorted({m.lower() for m in pattern.findall(query)}))
    has_digit = bool(re.search(r"\d", query))
    sentences = [s for s in re.split(r"[.?!]+\s*", query) if s.strip()]

    complexity = 0.08 + min(n_words / 40, 1.0) * 0.20
    if reasoning_hits:
        complexity += min(len(reasoning_hits), 3) * 0.15
        reasons.append(f"Reasoning cues: {', '.join(reasoning_hits)}")
    if has_digit and NUMERIC_CUE_RE.search(query) and not calc:
        complexity += 0.20
        reasons.append("Numeric word problem → needs careful arithmetic")
    if len(sentences) >= 2:
        complexity += 0.10
    if use_retrieval and CALC_INTENT_RE.search(query):
        complexity += 0.15
        reasons.append("Question over documents that likely needs a calculation")
    if use_retrieval and reasoning_hits:
        complexity += 0.10
    complexity = min(complexity, 1.0)

    risk = min(len(risk_hits), 3) * 0.35
    if risk_hits and ADVICE_RE.search(query):
        risk += 0.25
    risk = min(risk, 1.0)
    if risk_hits:
        reasons.append(f"Risk terms: {', '.join(risk_hits)} (risk {risk:.2f})")
    if calc:
        reasons.insert(0, "Whole query is plain arithmetic → safe calculator, no model needed")

    return Features(
        n_words=n_words,
        calc=calc,
        hits=rel.hits,
        coverage=rel.coverage,
        specific_terms=rel.specific_terms,
        use_retrieval=use_retrieval,
        retrieval_latency_s=rel.latency_s,
        reasoning_hits=reasoning_hits,
        risk_hits=risk_hits,
        complexity=complexity,
        risk=risk,
        reasons=reasons,
    )


def classify(features: Features) -> str:
    if features.calc:
        return "tool"
    if features.risk >= HIGH_RISK_MIN:
        return "high-risk"
    if features.complexity < EASY_MAX:
        return "easy"
    if features.complexity < MODERATE_MAX:
        return "moderate"
    return "hard"


def build_plan(features: Features, settings: Settings) -> Plan:
    tier = classify(features)
    policy = settings.policies[tier]
    use_retrieval = features.use_retrieval
    nodes = ["input", "estimator"]
    if tier == "tool":
        nodes += ["calculator"]
        label = "Calculator only (no model call)"
    else:
        if use_retrieval:
            nodes.append("retrieve")
        first = policy.ladder[0]
        nodes.append(first)
        if policy.verify == "always":
            nodes.append("verify")
        parts = []
        if use_retrieval:
            parts.append("RAG")
        parts.append(f"{first} model")
        if policy.verify == "always":
            parts.append("verification")
        label = " + ".join(parts)
        if len(policy.ladder) > 1:
            label += (
                " (revise with reviewer feedback if unsure)"
                if policy.ladder[1] == "revise"
                else f" (escalate to {policy.ladder[1]} if unsure)"
            )
    nodes += ["confidence", "output"]
    return Plan(tier, policy, use_retrieval, tier == "tool", label, nodes)


def preview_route(query: str, retriever: Retriever, settings: Settings, *, document_only: bool = False) -> dict:
    """Use the same estimator and planner as execution, without contacting a model."""
    features = estimate(" ".join(query.split()), retriever, settings, document_only=document_only)
    return {"features": features.to_dict(), "plan": build_plan(features, settings).to_dict()}
