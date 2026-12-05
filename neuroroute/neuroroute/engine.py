"""NeuroRoute engine + fixed baselines.

Flow:  Input -> Complexity/Risk Estimator -> Route plan -> Execution
       -> Confidence check -> Escalate (next rung) or Stop

Stop rules (the "when should the system stop reasoning" requirement):
  * confidence >= tier threshold                    -> stop, confident
  * two different model runs both abstain            -> stop, abstained (consensus)
  * call / cost / wall-clock budget exhausted        -> stop, budget_exhausted
  * escalation ladder exhausted                      -> stop, flagged low-confidence
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace

from .config import Settings, TierPolicy
from .confidence import (
    ABSTAIN_CONSENSUS_CONFIDENCE,
    REFERRAL_RE,
    VERDICT_SCORE,
    agreement,
    apply_caps,
    combine,
    grounding,
    hedge_score,
    is_abstain,
    parse_verdict,
    weakest_signal,
)
from .document_tools import answer_with_document_tool
from .llm import LLMError, LLMResult
from .prompts import DOCUMENT_ABSTAIN, generation_messages, revise_messages, verify_messages
from .retrieval import Retriever
from .router import build_plan, estimate

MODEL_STEP_KINDS = {"generate", "verify", "revise"}


@dataclass
class Step:
    kind: str  # estimate | retrieve | calculator | generate | verify | revise
    role: str | None = None
    model: str | None = None
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    ok: bool = True
    note: str = ""
    output: str = ""
    confidence: float | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class Trace:
    system: str
    query: str
    simulated: bool = False
    answer: str = ""
    tier: str = ""
    status: str = "pending"  # answered | low_confidence | abstained | error
    stop_reason: str = ""
    confidence: float | None = None
    signals: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    plan: dict = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)
    hits: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    escalations: int = 0
    total_latency_s: float = 0.0
    total_cost_usd: float = 0.0
    total_calls: int = 0
    total_tokens: int = 0
    error: str = ""

    def finalize(self) -> None:
        model_steps = [s for s in self.steps if s.kind in MODEL_STEP_KINDS]
        self.total_calls = len(model_steps)
        self.total_cost_usd = sum(s.cost_usd for s in model_steps)
        self.total_tokens = sum(s.prompt_tokens + s.completion_tokens for s in model_steps)
        generations = [s for s in model_steps if s.kind in ("generate", "revise") and s.ok]
        self.escalations = max(0, len(generations) - 1)

    def to_dict(self) -> dict:
        data = {k: v for k, v in self.__dict__.items() if k != "steps"}
        data["steps"] = [s.__dict__ for s in self.steps]
        return data


@dataclass
class Candidate:
    text: str
    role: str
    confidence: float
    signals: dict
    abstain: bool
    eligible: bool
    index: int


class Budget:
    def __init__(self, policy: TierPolicy, t0: float) -> None:
        self.policy, self.t0 = policy, t0
        self.calls = 0
        self.cost = 0.0

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def check(self) -> str | None:
        """None if another call is allowed, else the reason it is not."""
        if self.calls >= self.policy.max_calls:
            return f"call budget reached ({self.policy.max_calls} calls)"
        if self.cost >= self.policy.max_cost_usd > 0:
            return "cost budget reached"
        if self.elapsed() >= self.policy.max_latency_s:
            return f"time budget reached ({self.policy.max_latency_s:.0f}s)"
        return None

    def timeout(self, default: float) -> float:
        return max(2.0, min(default, self.policy.max_latency_s - self.elapsed()))


def _call_model(settings: Settings, backend, role: str, messages: list[dict], purpose: str, kind: str, timeout: float):
    spec = settings.models[role]
    step = Step(kind=kind, role=role, model=spec.model)
    started = time.perf_counter()
    try:
        result: LLMResult = backend.complete(spec, messages, purpose=purpose, timeout=timeout)
    except LLMError as exc:
        step.ok = False
        step.note = str(exc)
        step.latency_s = time.perf_counter() - started
        return step, None
    step.model = result.model
    step.latency_s = result.latency_s if result.simulated else time.perf_counter() - started
    step.prompt_tokens, step.completion_tokens = result.prompt_tokens, result.completion_tokens
    step.cost_usd = spec.cost(result.prompt_tokens, result.completion_tokens)
    step.output = result.text
    return step, result


def _document_answer(text: str, hits, trace: Trace) -> str:
    if is_abstain(text):
        return text
    citations = [int(value) for value in re.findall(r"\[(\d+)\]", text)]
    if not citations or any(not 1 <= number <= len(hits) for number in citations):
        trace.notes.append("The answer did not cite a valid retrieved excerpt.")
        return DOCUMENT_ABSTAIN
    return text


def _no_document_evidence(trace: Trace) -> None:
    trace.answer = DOCUMENT_ABSTAIN
    trace.status, trace.stop_reason, trace.confidence = "abstained", "no_document_evidence", 0.0
    trace.notes.append("No matching excerpt was found in the selected documents.")


class NeuroRouteEngine:
    def __init__(self, settings: Settings, retriever: Retriever, backend) -> None:
        self.settings, self.retriever, self.backend = settings, retriever, backend

    def run(self, query: str, force_retrieval: bool = False, *, document_only: bool = False) -> Trace:
        t0 = time.perf_counter()
        trace = Trace(system="neuroroute", query=query, simulated=getattr(self.backend, "simulated", False))
        try:
            self._run(" ".join(query.split()), trace, t0, document_only=document_only or force_retrieval)
        except Exception as exc:  # last-resort guard: the UI must never crash
            trace.status, trace.stop_reason = "error", "error"
            trace.error = f"{type(exc).__name__}: {exc}"
        trace.total_latency_s = time.perf_counter() - t0
        trace.finalize()
        return trace

    # ------------------------------------------------------------------ internals
    def _run(self, query: str, trace: Trace, t0: float, *, document_only: bool = False) -> None:
        if not query:
            raise ValueError("Empty query")
        started = time.perf_counter()
        feats = estimate(query, self.retriever, self.settings, document_only=document_only)
        plan = build_plan(feats, self.settings)
        estimate_time = time.perf_counter() - started
        if plan.use_retrieval:
            estimate_time = max(0.0, estimate_time - feats.retrieval_latency_s)
        trace.tier, trace.features, trace.plan = plan.tier, feats.to_dict(), plan.to_dict()
        trace.steps.append(
            Step("estimate", latency_s=estimate_time, note=f"tier={plan.tier} · complexity {feats.complexity:.2f} · risk {feats.risk:.2f}")
        )

        # ---- tool path: no model at all
        if plan.use_calculator and feats.calc:
            step = Step("calculator", latency_s=0.0, note=f"safe parser evaluated: {feats.calc.expression}", output=feats.calc.answer)
            trace.steps.append(step)
            trace.answer, trace.confidence = feats.calc.answer, 0.98
            trace.signals = {"tool": 1.0}
            trace.status, trace.stop_reason = "answered", "tool_exact"
            return

        hits = feats.hits if plan.use_retrieval else []
        if plan.use_retrieval:
            sources = "; ".join(f"{h.chunk.label} ({h.coverage:.0%})" for h in hits)
            trace.steps.append(Step("retrieve", latency_s=feats.retrieval_latency_s, note=sources))
        trace.hits = [h.to_dict() for h in hits]
        if plan.use_retrieval and not hits:
            _no_document_evidence(trace)
            return

        if hits and plan.tier != "high-risk":
            tool_started = time.perf_counter()
            document_answer = answer_with_document_tool(query, hits)
            if document_answer:
                trace.answer = document_answer.cited_text
                trace.steps.append(Step(
                    "calculator", latency_s=time.perf_counter() - tool_started,
                    note=document_answer.operation, output=trace.answer,
                ))
                trace.plan = replace(
                    plan, policy=self.settings.policies["tool"], use_calculator=True,
                    label="Retrieval + local calculation or policy check",
                    planned_nodes=["input", "estimator", "retrieve", "calculator", "confidence", "output"],
                ).to_dict()
                trace.notes.append("Retrieved evidence supplied the inputs for a local calculation or policy check.")
                trace.status, trace.stop_reason, trace.confidence = "answered", "document_tool", 0.98
                trace.signals = {"tool": 1.0}
                return
        context = "\n".join(h.chunk.text for h in hits)

        policy, budget = plan.policy, Budget(plan.policy, t0)
        candidates: list[Candidate] = []
        critique = ""
        last_failure = ""
        stop_reason = "ladder_exhausted"

        for idx, rung in enumerate(policy.ladder):
            blocked = budget.check()
            if blocked:
                stop_reason = "budget_exhausted"
                trace.notes.append(f"Stopped: {blocked}.")
                break
            role = "large" if rung == "revise" else rung
            previous = candidates[-1] if candidates else None

            # a revision needs a reviewer note: get one if we do not have it yet
            if rung == "revise" and previous is not None and not critique:
                critique = self._get_critique(query, previous, hits, trace, budget)
                blocked = budget.check()
                if blocked:
                    stop_reason = "budget_exhausted"
                    trace.notes.append(f"Stopped: {blocked}.")
                    break

            if rung == "revise" and previous is not None:
                messages = revise_messages(query, hits, previous.text, critique, document_only=plan.use_retrieval)
                kind, purpose = "revise", "revise"
            else:
                messages = generation_messages(query, hits, document_only=plan.use_retrieval)
                kind, purpose = "generate", "generate"

            step, result = _call_model(
                self.settings, self.backend, role, messages, purpose, kind, budget.timeout(self.settings.timeout_s)
            )
            budget.calls += 1
            budget.cost += step.cost_usd
            trace.steps.append(step)
            if result is None:
                last_failure = step.note
                trace.notes.append(f"{role} model failed ({step.note[:120]}) → trying the next rung.")
                continue

            answer = _document_answer(result.text, hits, trace) if plan.use_retrieval else result.text
            abstained = is_abstain(answer)
            signals: dict[str, float | None] = {
                "retrieval": hits[0].coverage if hits else None,
                "grounding": grounding(answer, context) if hits else None,
                "hedge": hedge_score(answer),
                "agreement": (
                    agreement(answer, previous.text)
                    if previous and hedge_score(answer) >= 0.7 and hedge_score(previous.text) >= 0.7
                    else None
                ),
                "prior": max(0.0, 1.0 - feats.complexity),
                "verifier": None,
            }
            confidence = combine(signals)

            if self._should_verify(policy, confidence, abstained or hedge_score(answer) <= 0.3):
                vstep, vres = self._verify(query, answer, hits, budget, trace)
                if vres is not None:
                    verdict, reason = parse_verdict(vres.text)
                    signals["verifier"] = VERDICT_SCORE[verdict]
                    critique = reason
                    vstep.note = f"{verdict}: {reason}"
                    confidence = combine(signals)
                elif vstep is not None:
                    trace.notes.append(f"Verification failed ({vstep.note[:100]}).")

            confidence, cap_notes = apply_caps(confidence, answer, plan.tier, abstained)
            trace.notes.extend(cap_notes)
            step.confidence = confidence
            step.meta["signals"] = {k: v for k, v in signals.items() if v is not None}
            eligible = abstained or policy.verify != "always" or (
                signals["verifier"] == VERDICT_SCORE["SUPPORTED"]
                and (plan.tier != "high-risk" or bool(REFERRAL_RE.search(answer)))
            )
            candidates.append(Candidate(answer, role, confidence, signals, abstained, eligible, idx))

            # ---- stop / escalate decision
            if abstained and previous is not None and previous.abstain:
                candidates[-1].confidence = ABSTAIN_CONSENSUS_CONFIDENCE
                stop_reason = "abstained_consensus"
                trace.notes.append("Both model runs say the documents do not contain the answer → stopping and abstaining.")
                break
            if eligible and confidence >= policy.threshold and not abstained:
                stop_reason = "confident"
                break
            if idx < len(policy.ladder) - 1:
                nxt = "large" if policy.ladder[idx + 1] == "revise" else policy.ladder[idx + 1]
                reason = (f"confidence {confidence:.2f} below {policy.threshold:.2f} ({weakest_signal(signals)})"
                          if eligible else "mandatory review did not approve this answer")
                trace.notes.append(f"Escalation: {role} → {nxt} ({reason}).")

        trace.stop_reason = stop_reason
        if not candidates:
            trace.status, trace.stop_reason = "error", "error"
            trace.error = last_failure or "No model produced an answer."
            return

        eligible_candidates = [candidate for candidate in candidates if candidate.eligible]
        if not eligible_candidates:
            trace.status = "low_confidence"
            trace.stop_reason = "review_required"
            trace.answer = "I couldn’t verify an answer to this question. Please consult a qualified professional."
            trace.confidence = None
            return
        best = max(eligible_candidates, key=lambda c: (c.confidence, c.index))
        trace.answer, trace.signals = best.text, {k: v for k, v in best.signals.items() if v is not None}
        trace.confidence = best.confidence
        if best.abstain:
            trace.status = "abstained"
        elif best.confidence >= policy.threshold:
            trace.status = "answered"
        else:
            trace.status = "low_confidence"
            trace.notes.append("Final confidence is below the tier threshold → flagged for human review.")

    def _should_verify(self, policy: TierPolicy, confidence: float, already_doubtful: bool) -> bool:
        if already_doubtful:  # abstained or openly unsure: escalate directly, do not pay for a review
            return False
        if policy.verify == "always":
            return True
        if policy.verify == "on_doubt":
            return confidence < policy.threshold + policy.verify_margin
        return False

    def _verify(self, query: str, answer: str, hits, budget: Budget, trace: Trace):
        blocked = budget.check()
        if blocked:
            trace.notes.append(f"Verification skipped: {blocked}.")
            return None, None
        step, result = _call_model(
            self.settings, self.backend, "verifier", verify_messages(query, answer, hits), "verify", "verify",
            budget.timeout(self.settings.timeout_s),
        )
        trace.steps.append(step)
        budget.calls += 1
        budget.cost += step.cost_usd
        return step, result

    def _get_critique(self, query: str, previous: Candidate, hits, trace: Trace, budget: Budget) -> str:
        vstep, vres = self._verify(query, previous.text, hits, budget, trace)
        if vres is None:
            return ""
        verdict, reason = parse_verdict(vres.text)
        vstep.note = f"{verdict}: {reason}"
        return reason


class FixedPipeline:
    """The baseline NeuroRoute must beat: always retrieve, always the same model, no verification."""

    def __init__(self, settings: Settings, retriever: Retriever, backend, role: str = "large") -> None:
        self.settings, self.retriever, self.backend, self.role = settings, retriever, backend, role

    @property
    def name(self) -> str:
        return f"fixed-{self.role}"

    def run(self, query: str, *, document_only: bool = False) -> Trace:
        t0 = time.perf_counter()
        trace = Trace(system=self.name, query=query, simulated=getattr(self.backend, "simulated", False))
        trace.tier = "fixed"
        try:
            q = " ".join(query.split())
            if not q:
                raise ValueError("Empty query")
            search = self.retriever.document_hits if document_only else self.retriever.search
            hits = search(q, self.settings.top_k)
            trace.hits = [h.to_dict() for h in hits]
            if hits:
                trace.steps.append(Step("retrieve", latency_s=time.perf_counter() - t0, note="always retrieves top-k"))
            if document_only and not hits:
                _no_document_evidence(trace)
                trace.total_latency_s = time.perf_counter() - t0
                return trace
            step, result = _call_model(
                self.settings, self.backend, self.role, generation_messages(q, hits, document_only=document_only), "generate", "generate",
                self.settings.timeout_s,
            )
            trace.steps.append(step)
            if result is None:
                trace.status, trace.stop_reason, trace.error = "error", "error", step.note
            else:
                trace.answer = _document_answer(result.text, hits, trace) if document_only else result.text
                trace.status = "abstained" if is_abstain(trace.answer) else "answered"
                trace.stop_reason = "single_pass"
        except Exception as exc:
            trace.status, trace.stop_reason = "error", "error"
            trace.error = f"{type(exc).__name__}: {exc}"
        trace.total_latency_s = time.perf_counter() - t0
        trace.finalize()
        return trace
