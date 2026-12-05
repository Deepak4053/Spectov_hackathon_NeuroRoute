"""Central configuration: models, prices, per-tier policies.

Everything here can be overridden with environment variables, a local `.env`
file, or Streamlit secrets (for deployment). Nothing secret is ever hardcoded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"
QUESTIONS_PATH = ROOT / "data" / "questions.json"
RESULTS_DIR = ROOT / "results"

GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _load_dotenv() -> None:
    """Tiny .env loader (no extra dependency). Real env vars win over the file."""
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _get(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value not in (None, ""):
        return value
    try:  # Streamlit Cloud / local secrets.toml
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(_get(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class ModelSpec:
    """One model endpoint (any OpenAI-compatible provider)."""

    role: str
    model: str
    base_url: str
    api_key: str = field(repr=False)
    price_in: float  # USD per 1M input tokens (PLACEHOLDER - verify on the pricing page)
    price_out: float  # USD per 1M output tokens
    max_tokens: int
    reasoning_effort: str | None = None

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1_000_000

    @property
    def ready(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)


@dataclass(frozen=True)
class TierPolicy:
    """How much effort a query tier is allowed to use, and when to stop."""

    name: str
    threshold: float  # confidence needed to stop reasoning
    ladder: tuple[str, ...]  # generation rungs tried in order
    verify: str  # "never" | "on_doubt" | "always"
    max_calls: int  # hard cap on model calls (generation + verification)
    max_cost_usd: float  # hard cap on estimated spend
    max_latency_s: float  # hard cap on wall-clock time
    verify_margin: float = 0.05  # on_doubt: verify if confidence < threshold + margin


DEFAULT_POLICIES: dict[str, TierPolicy] = {
    "tool": TierPolicy("tool", 0.90, (), "never", 0, 0.0, 5.0),
    "easy": TierPolicy("easy", 0.60, ("small", "large"), "never", 3, 0.010, 20.0),
    "moderate": TierPolicy("moderate", 0.65, ("small", "large"), "on_doubt", 4, 0.020, 40.0),
    "hard": TierPolicy("hard", 0.70, ("large", "revise"), "on_doubt", 5, 0.040, 60.0),
    "high-risk": TierPolicy("high-risk", 0.80, ("large", "revise"), "always", 5, 0.050, 75.0),
}


@dataclass(frozen=True)
class Settings:
    backend: str  # "live" | "demo"
    models: dict[str, ModelSpec]
    policies: dict[str, TierPolicy] = field(default_factory=lambda: dict(DEFAULT_POLICIES))
    timeout_s: float = 45.0
    max_retries: int = 3
    top_k: int = 3
    eval_delay_s: float = 0.0
    retrieval_min_coverage: float = 0.24
    demo_latency_scale: float = 1.0
    usd_inr_rate: float = 93.0431

    @property
    def live_ready(self) -> bool:
        return all(spec.ready for spec in self.models.values())


def _spec(role: str, default_model: str, default_in: float, default_out: float, default_tokens: int, session_key: str = "") -> ModelSpec:
    prefix = role.upper()
    api_key = (
        _get(f"{prefix}_API_KEY")
        or _get("LLM_API_KEY")
        or _get("GEMINI_API_KEY")
        or _get("GOOGLE_API_KEY")
        or ""
    )
    endpoint = _get(f"{prefix}_BASE_URL") or _get("LLM_BASE_URL") or GEMINI_OPENAI_BASE
    model = _get(f"{prefix}_MODEL", default_model) or default_model
    if session_key:
        if endpoint.rstrip("/") != GEMINI_OPENAI_BASE.rstrip("/"):
            model = default_model
        endpoint, api_key = GEMINI_OPENAI_BASE, session_key
    return ModelSpec(
        role=role,
        model=model,
        base_url=endpoint,
        api_key=api_key,
        price_in=_get_float(f"{prefix}_PRICE_IN", default_in),
        price_out=_get_float(f"{prefix}_PRICE_OUT", default_out),
        max_tokens=int(_get_float(f"{prefix}_MAX_TOKENS", default_tokens)),
        reasoning_effort=_get(f"{prefix}_REASONING_EFFORT"),
    )


def load_settings(backend: str | None = None, *, session_key: str = "") -> Settings:
    """Build settings. backend: None/'auto' -> live if keys exist, else demo."""
    session_key = session_key.strip()
    small = _spec("small", "gemini-3.1-flash-lite", 0.10, 0.40, 600, session_key)
    large = _spec("large", "gemini-3.6-flash", 0.50, 3.00, 1000, session_key)
    # The verifier defaults to the large model; point VERIFIER_MODEL / VERIFIER_BASE_URL
    # at a different model or provider for a more independent check.
    verifier_default = _spec("verifier", large.model, large.price_in, large.price_out, 300, session_key)
    models = {"small": small, "large": large, "verifier": verifier_default}

    choice = (backend or _get("NEUROROUTE_BACKEND", "auto") or "auto").lower()
    ready = all(spec.ready for spec in models.values())
    if choice == "live":
        resolved = "live"
    elif choice == "demo":
        resolved = "demo"
    else:
        resolved = "live" if ready else "demo"

    return Settings(
        backend=resolved,
        models=models,
        timeout_s=_get_float("REQUEST_TIMEOUT_S", 45.0),
        max_retries=int(_get_float("MAX_RETRIES", 3)),
        top_k=int(_get_float("TOP_K", 3)),
        eval_delay_s=_get_float("EVAL_DELAY_S", 0.0),
        retrieval_min_coverage=_get_float("RETRIEVAL_MIN_COVERAGE", 0.24),
        demo_latency_scale=_get_float("DEMO_LATENCY_SCALE", 1.0),
        # RBI reference rate (₹93.0431/USD, Dec 4 2026); override with USD_INR_RATE.
        usd_inr_rate=_get_float("USD_INR_RATE", 93.0431),
    )
