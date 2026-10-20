import json

import httpx
import pytest

from benchmarks.tau2_airline.transport import OpenRouter, ProviderError, TokenLimit


def transport(response):
    saved, requests = [], []

    def send(request):
        requests.append(request)
        return response

    client = httpx.Client(transport=httpx.MockTransport(send))
    return (
        OpenRouter(
            api_key="secret-test-key", save=lambda k, v: saved.append((k, v)), client=client
        ),
        saved,
        requests,
    )


def test_exact_capture_usage_and_credentials_excluded():
    raw = {
        "choices": [{"message": {"content": "{}"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14, "cost": 0.001},
    }
    model, saved, requests = transport(httpx.Response(200, json=raw))
    messages = [{"role": "user", "content": "test"}]
    assert model.complete(messages, actor="agent", json_mode=True) == raw
    assert model.metrics()["total_tokens"] == 14
    assert saved[0][1]["request"] == json.loads(requests[0].content)
    assert json.loads(saved[1][1]["body"]) == raw
    assert "secret-test-key" not in json.dumps(saved)
    assert len(requests) == 1


def test_failed_request_is_preserved_and_never_retried():
    model, saved, requests = transport(httpx.Response(429, json={"error": "rate limit"}))
    with pytest.raises(ProviderError):
        model.complete([], actor="agent")
    assert len(requests) == 1 and saved[-1][1]["status"] == 429
    assert not model.metrics()["usage_complete"]
    with pytest.raises(TokenLimit):
        model.complete([], actor="agent")
    assert len(requests) == 1


def test_missing_usage_stops_without_inventing_zero_cost():
    model, saved, requests = transport(
        httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    )
    with pytest.raises(ProviderError):
        model.complete([], actor="user_simulator")
    assert not model.metrics()["usage_complete"]
    assert saved[-1][0] == "model_response"


def test_interrupt_marks_usage_unknown_and_preserves_request_identity():
    saved = []

    def interrupt(request):
        raise KeyboardInterrupt()

    model = OpenRouter(
        api_key="unused",
        save=lambda k, v: saved.append((k, v)),
        client=httpx.Client(transport=httpx.MockTransport(interrupt)),
    )
    with pytest.raises(KeyboardInterrupt):
        model.complete([], actor="agent")
    assert not model.metrics()["usage_complete"]
    assert saved[-1] == (
        "model_error",
        {"number": 1, "actor": "agent", "type": "KeyboardInterrupt", "received_response": False},
    )
