import os
import sys
from pathlib import Path

# Tests never touch a real API: force the simulated backend and remove artificial delays.
os.environ["NEUROROUTE_BACKEND"] = "demo"
os.environ["DEMO_LATENCY_SCALE"] = "0"
for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_API_KEY"):
    os.environ.pop(key, None)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from neuroroute.config import DOCS_DIR, load_settings  # noqa: E402
from neuroroute.llm import LLMError, LLMResult, make_backend  # noqa: E402
from neuroroute.retrieval import Retriever  # noqa: E402


@pytest.fixture(scope="session")
def settings():
    return load_settings("demo")


@pytest.fixture(scope="session")
def retriever():
    return Retriever.from_directory(DOCS_DIR)


@pytest.fixture()
def backend(settings):
    return make_backend(settings)


class ScriptedBackend:
    """Fake backend: returns scripted text per (role, purpose); can also fail."""

    simulated = True

    def __init__(self, script=None, fail_roles=()):
        self.script = script or {}
        self.fail_roles = set(fail_roles)
        self.calls = []

    def complete(self, spec, messages, *, purpose="generate", timeout=None, max_tokens=None):
        self.calls.append((spec.role, purpose))
        if spec.role in self.fail_roles:
            raise LLMError(f"{spec.role} is down")
        text = self.script.get((spec.role, purpose)) or self.script.get(purpose) or "ok"
        return LLMResult(text, 100, 20, 0.01, spec.model, True)


@pytest.fixture()
def scripted():
    return ScriptedBackend
