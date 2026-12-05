"""Exercise the LIVE code path with the real `openai` client against a local fake server.

No internet or API key needed: this proves retries, error mapping, token accounting and the
full engine loop work over HTTP, so the only thing left to verify with a real key is the model itself.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from neuroroute.config import ModelSpec, Settings
from neuroroute.engine import NeuroRouteEngine
from neuroroute.llm import LLMError, LiveBackend

QUEUE: list[tuple[int, dict, dict]] = []  # (status, json body, headers) consumed one per request
SEEN: list[dict] = []


def ok_body(text="The capital of France is Paris.", pt=120, ct=9):
    return {"id": "x", "object": "chat.completion", "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("content-length", 0))
        SEEN.append(json.loads(self.rfile.read(length) or b"{}"))
        status, body, headers = QUEUE.pop(0) if QUEUE else (200, ok_body(), {})
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


@pytest.fixture()
def live(server, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr("neuroroute.llm.time.sleep", lambda s: None)  # no real backoff waits in tests
    QUEUE.clear()
    SEEN.clear()

    def spec(role, **kw):
        return ModelSpec(role, f"{role}-model", server, "test-key", 0.1, 0.4, 200, **kw)

    models = {r: spec(r) for r in ("small", "large", "verifier")}
    settings = Settings(backend="live", models=models, max_retries=2, timeout_s=20)
    return settings, LiveBackend(settings)


MSG = [{"role": "user", "content": "Question: capital of France?"}]


def test_success_parses_text_and_real_usage(live):
    settings, backend = live
    res = backend.complete(settings.models["small"], MSG)
    assert res.text.endswith("Paris.") and (res.prompt_tokens, res.completion_tokens) == (120, 9)
    assert SEEN[0]["model"] == "small-model" and SEEN[0]["temperature"] == 0.0 and SEEN[0]["max_tokens"] == 200


def test_rate_limit_is_retried_then_succeeds(live):
    settings, backend = live
    QUEUE.extend([(429, {"error": {"message": "slow down"}}, {"retry-after": "0"}), (200, ok_body(), {})])
    assert backend.complete(settings.models["small"], MSG).text
    assert len(SEEN) == 2


def test_server_errors_exhaust_retries_with_clear_message(live):
    settings, backend = live
    QUEUE.extend([(500, {"error": {"message": "boom"}}, {})] * 5)
    with pytest.raises(LLMError, match="after 3 attempts"):
        backend.complete(settings.models["small"], MSG)
    assert len(SEEN) == 3  # 1 try + max_retries


def test_bad_key_is_not_retried(live):
    settings, backend = live
    QUEUE.extend([(401, {"error": {"message": "bad key"}}, {})] * 3)
    with pytest.raises(LLMError, match="Authentication failed"):
        backend.complete(settings.models["large"], MSG)
    assert len(SEEN) == 1


def test_unknown_model_gives_actionable_error(live):
    settings, backend = live
    QUEUE.append((404, {"error": {"message": "model not found"}}, {}))
    with pytest.raises(LLMError, match="check the model name"):
        backend.complete(settings.models["large"], MSG)


def test_empty_thinking_response_explains_the_fix(live):
    settings, backend = live
    QUEUE.append((200, ok_body(text=""), {}))
    with pytest.raises(LLMError, match="MAX_TOKENS"):
        backend.complete(settings.models["small"], MSG)


def test_reasoning_effort_is_forwarded_only_when_set(live, server):
    settings, backend = live
    backend.complete(settings.models["small"], MSG)
    assert "reasoning_effort" not in SEEN[-1]
    spec = ModelSpec("small", "m", server, "k", 0.1, 0.4, 200, reasoning_effort="low")
    backend.complete(spec, MSG)
    assert SEEN[-1]["reasoning_effort"] == "low"


def test_unconfigured_model_fails_fast(live):
    settings, backend = live
    bad = ModelSpec("small", "m", "http://x/v1", "", 0.1, 0.4, 100)
    with pytest.raises(LLMError, match="not configured"):
        backend.complete(bad, MSG)


def test_full_engine_loop_over_http(live):
    settings, backend = live
    QUEUE.append((200, ok_body("The capital of France is Paris."), {}))
    trace = NeuroRouteEngine(settings, __import__("neuroroute.retrieval", fromlist=["Retriever"]).Retriever(), backend).run(
        "What is the capital of France?"
    )
    assert trace.status == "answered" and not trace.simulated
    assert trace.total_calls == 1 and trace.total_cost_usd == pytest.approx((120 * 0.1 + 9 * 0.4) / 1e6)
