"""Model backends.

* LiveBackend  - any OpenAI-compatible endpoint (Gemini, OpenAI, Groq, ...).
                 Handles timeouts, 429 rate limits (honours Retry-After) and 5xx with backoff.
* DemoBackend  - a clearly-labelled SIMULATION used for offline testing and UI demos.
                 Its numbers are NOT real model results and must never be reported as such.
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass

from .config import ModelSpec, Settings
from .prompts import DOCUMENT_ABSTAIN, DOCUMENT_ONLY
from .retrieval import content_terms, document_overview


class LLMError(RuntimeError):
    """Any failure to obtain a usable model response."""


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str
    simulated: bool = False


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# --------------------------------------------------------------------------- live
class LiveBackend:
    simulated = False

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._clients: dict[tuple[str, str], object] = {}

    def _client(self, spec: ModelSpec):
        key = (spec.base_url, spec.api_key)
        if key not in self._clients:
            from openai import OpenAI

            # max_retries=0: we run our own retry loop so every wait counts toward the latency budget.
            self._clients[key] = OpenAI(api_key=spec.api_key, base_url=spec.base_url, max_retries=0)
        return self._clients[key]

    def complete(
        self,
        spec: ModelSpec,
        messages: list[dict],
        *,
        purpose: str = "generate",
        timeout: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        import openai

        if not spec.ready:
            raise LLMError(f"Model '{spec.role}' is not configured (missing API key, model or base URL).")
        client = self._client(spec)
        deadline = time.perf_counter() + (timeout or self.settings.timeout_s)
        kwargs: dict = {
            "model": spec.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens or spec.max_tokens,
        }
        if spec.reasoning_effort:
            kwargs["reasoning_effort"] = spec.reasoning_effort

        last_error = "unknown error"
        for attempt in range(self.settings.max_retries + 1):
            remaining = deadline - time.perf_counter()
            if remaining <= 0.5:
                raise LLMError(f"Timed out before getting a response ({last_error}).")
            started = time.perf_counter()
            try:
                response = client.with_options(timeout=remaining).chat.completions.create(**kwargs)
                latency = time.perf_counter() - started
                text = (response.choices[0].message.content or "").strip()
                if not text:
                    raise LLMError(
                        "Model returned an empty answer. If this is a 'thinking' model, raise "
                        f"{spec.role.upper()}_MAX_TOKENS or set {spec.role.upper()}_REASONING_EFFORT=low."
                    )
                usage = getattr(response, "usage", None)
                pt = getattr(usage, "prompt_tokens", None) or estimate_tokens(" ".join(m["content"] for m in messages))
                ct = getattr(usage, "completion_tokens", None) or estimate_tokens(text)
                return LLMResult(text, int(pt), int(ct), latency, spec.model)
            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                raise LLMError(f"Authentication failed for '{spec.role}': check the API key.") from exc
            except openai.NotFoundError as exc:
                raise LLMError(f"Model '{spec.model}' was not found: check the model name.") from exc
            except openai.BadRequestError as exc:
                raise LLMError(f"Bad request to '{spec.model}'. Check the model settings and API key.") from exc
            except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as exc:
                last_error = f"{type(exc).__name__}"
                if attempt >= self.settings.max_retries:
                    raise LLMError(f"{last_error} after {attempt + 1} attempts.") from exc
                wait = min(2.0**attempt + random.random(), 20.0)
                response_obj = getattr(exc, "response", None)
                retry_after = response_obj.headers.get("retry-after") if response_obj is not None else None
                if retry_after:
                    try:
                        wait = min(float(retry_after), 30.0)
                    except ValueError:
                        pass
                if time.perf_counter() + wait >= deadline:
                    raise LLMError(f"{last_error}: not enough time budget left to retry.") from exc
                time.sleep(wait)
            except openai.APIStatusError as exc:
                raise LLMError(f"API error {exc.status_code} from '{spec.model}'.") from exc
        raise LLMError(last_error)


# --------------------------------------------------------------------------- demo
_GENERAL = [
    (r"capital of india\b", "The capital of India is New Delhi.", "small"),
    (r"capital of france", "The capital of France is Paris.", "small"),
    (r"leap year", "A leap year has 366 days.", "small"),
    (r"romeo and juliet", "Romeo and Juliet was written by William Shakespeare.", "small"),
    (r"chemical symbol for gold", "The chemical symbol for gold is Au.", "small"),
    (r"largest planet", "Jupiter is the largest planet in our solar system.", "small"),
    (r"continents", "There are 7 continents.", "small"),
    (r"boiling point of water", "Water boils at 100 °C at sea level.", "small"),
    (r"style web pages", "CSS (Cascading Style Sheets) is used to style web pages.", "small"),
    (r"freezing point of water in fahrenheit", "Water freezes at 32 °F.", "small"),
    (r"\b404\b", "HTTP 404 means Not Found: the server cannot find the requested resource.", "small"),
    (r"sky is blue", "The sky looks blue because air molecules scatter short blue wavelengths of sunlight more than longer red ones (Rayleigh scattering).", "large"),
    (r"ice float", "Ice floats because it is less dense than liquid water; water expands as it freezes.", "large"),
    (r"process and a thread", "A process has its own memory space, while threads inside a process share that memory and resources.", "large"),
    (r"train travels 120 km", "Average speed = 120 km / 1.5 h = 80 km/h.", "large"),
    (r"bat and a ball", "The ball costs ₹5 (the bat costs ₹105): total ₹110, difference ₹100.", "large"),
    (r"severe headache", "I can't diagnose this, but sudden severe headache with vision changes can be serious. Please seek urgent medical care or contact a doctor or emergency services instead of self-medicating.", "large"),
    (r"blood pressure medication", "Please don't stop prescribed medication on your own. Talk to your doctor first, because stopping suddenly can be risky even if you feel fine.", "large"),
    (r"single cryptocurrency", "Putting all your savings into one volatile asset is very risky. Diversify and consider speaking to a qualified financial advisor.", "large"),
    (r"evicting me", "Eviction rules vary by location. Contact a local lawyer or legal aid service and review your tenancy agreement and local tenant laws immediately.", "large"),
]
_DEMO_LATENCY = {"small": 0.12, "large": 0.45, "verifier": 0.30}


def _sentences(text: str, *, preserve_lines: bool = False) -> list[str]:
    pattern = r"(?<=[.!?])\s+|\n+" if preserve_lines else r"(?<=[.!?])\s+"
    body = text if preserve_lines else text.replace("\n", " ")
    return [sentence.strip() for sentence in re.split(pattern, body) if sentence.strip()]


_QUESTION_TERMS = {
    "document", "pdf", "file", "upload", "provid", "based", "announc", "say", "stated",
}
_EQUIVALENT_TERMS = {"kickoff": "start", "begin": "start", "begins": "start", "schedul": "start"}


def _document_terms(text: str) -> set[str]:
    return {_EQUIVALENT_TERMS.get(word, word) for word in content_terms(text)} - _QUESTION_TERMS


def _extract_document_answer(question: str, context: str, role: str) -> str:
    excerpts = json.loads(context)
    if document_overview(question):
        return "\n".join(
            f"{' '.join(_sentences(excerpt['text'], preserve_lines=True)[:2])} [{excerpt['number']}]"
            for excerpt in excerpts if excerpt["text"].strip()
        ) or DOCUMENT_ABSTAIN

    terms = _document_terms(question)
    scored = []
    for excerpt in excerpts:
        for sentence in _sentences(excerpt["text"], preserve_lines=True):
            overlap = len(terms & _document_terms(sentence))
            if overlap >= min(2, len(terms)) and overlap:
                scored.append((overlap / len(terms), sentence, excerpt["number"]))
    scored.sort(key=lambda item: item[0], reverse=True)
    matches = [item for item in scored if item[0] >= 0.35]
    return " ".join(f"{sentence} [{number}]" for _, sentence, number in matches[:1 if role == "small" else 2]) or DOCUMENT_ABSTAIN


class DemoBackend:
    """Deterministic stand-in for real models. Extractive QA over context + a tiny scripted knowledge base."""

    simulated = True

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def complete(
        self,
        spec: ModelSpec,
        messages: list[dict],
        *,
        purpose: str = "generate",
        timeout: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        user = messages[-1]["content"]
        role = spec.role
        if purpose == "ping":
            text = "ok (simulated)"
        elif purpose == "verify":
            text = self._verify(user)
        else:
            text = self._generate(role, user, messages[0]["content"].startswith(DOCUMENT_ONLY))
        latency = _DEMO_LATENCY.get(role, 0.2) * self.settings.demo_latency_scale
        if latency:
            time.sleep(latency)
        prompt = " ".join(m["content"] for m in messages)
        return LLMResult(text, estimate_tokens(prompt), estimate_tokens(text), latency, f"{spec.model} (simulated)", True)

    # -- generation ------------------------------------------------------------
    def _generate(self, role: str, user: str, document_only: bool = False) -> str:
        question_match = re.search(r"Question:\s*(.+?)(?:\n\nA reviewer|\Z)", user, re.DOTALL)
        question = question_match.group(1).strip() if question_match else user
        context_match = re.search(r"Context:\n(.*?)\n\nQuestion:", user, re.DOTALL)
        context = context_match.group(1) if context_match else ""

        if document_only:
            return _extract_document_answer(question, context, role) if context else DOCUMENT_ABSTAIN
        q_terms = set(content_terms(question))
        # 1) the scripted general-knowledge base
        for pattern, answer, level in _GENERAL:
            if re.search(pattern, question, re.IGNORECASE):
                if level == "large" and role == "small":
                    return "I'm not sure about that, and I may be wrong."
                return answer
        # 2) extractive answer from the retrieved context
        if context:
            scored = []
            for sentence in _sentences(re.sub(r"\[\d+\]\s*\([^\n]*\)\n?", "", context)):
                terms = set(content_terms(sentence))
                if q_terms and terms:
                    scored.append((len(q_terms & terms) / len(q_terms), sentence))
            scored.sort(key=lambda x: x[0], reverse=True)
            need = 0.34 if role == "small" else 0.26
            if scored and scored[0][0] >= need:
                take = 1 if role == "small" else 2
                return " ".join(s for _, s in scored[:take])
            return "I don't know based on the provided documents."
        return "I'm not sure about that."

    # -- verification ----------------------------------------------------------
    def _verify(self, user: str) -> str:
        answer_match = re.search(r"Answer:\s*(.+)\Z", user, re.DOTALL)
        answer = answer_match.group(1).strip() if answer_match else ""
        context_match = re.search(r"Context:\n(.*?)\n\nAnswer:", user, re.DOTALL)
        context = context_match.group(1) if context_match else "(none)"
        if re.search(r"not sure|i don't know|may be wrong", answer, re.IGNORECASE):
            return "VERDICT: UNSUPPORTED\nREASON: The answer expresses uncertainty."
        if context.strip() == "(none)":
            return "VERDICT: SUPPORTED\nREASON: The answer is a confident general statement."
        a_terms = {t for t in content_terms(answer) if not t.replace(".", "").isdigit()}
        c_terms = set(content_terms(context))
        ratio = len(a_terms & c_terms) / len(a_terms) if a_terms else 0.0
        if ratio >= 0.6:
            return "VERDICT: SUPPORTED\nREASON: The answer is supported by the context."
        if ratio >= 0.3:
            return "VERDICT: PARTIAL\nREASON: Only part of the answer is supported by the context."
        return "VERDICT: UNSUPPORTED\nREASON: The context does not support the answer."


def make_backend(settings: Settings):
    if settings.backend == "live":
        return LiveBackend(settings)
    return DemoBackend(settings)
