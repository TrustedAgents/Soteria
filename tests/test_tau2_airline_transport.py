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
    model, saved, requests = transport(httpx.Response(500, json={"error": "server"}))
    with pytest.raises(ProviderError):
        model.complete([], actor="agent")
    assert len(requests) == 1 and saved[-1][1]["status"] == 500
    assert not model.metrics()["usage_complete"]
    with pytest.raises(TokenLimit):
        model.complete([], actor="agent")
    assert len(requests) == 1


def test_a_rate_limit_is_waited_out_a_bounded_number_of_times(monkeypatch):
    import benchmarks.tau2_airline.transport as module

    waits = []
    monkeypatch.setattr(module.time, "sleep", waits.append)
    limited = httpx.Response(429, json={"error": {"message": "Please wait 16 seconds"}})
    model, saved, requests = transport(limited)
    with pytest.raises(ProviderError):
        model.complete([], actor="agent")
    # The first request and four retries; each refusal is recorded, none used tokens.
    assert len(requests) == 1 + model.rate_limit_retries
    assert waits == [17.0] * model.rate_limit_retries
    assert [kind for kind, _ in saved].count("model_rate_limited") == model.rate_limit_retries
    assert saved[-1][1]["status"] == 429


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


def portkey(response, **options):
    from benchmarks.tau2_airline.transport import Portkey

    saved, requests = [], []

    def send(request):
        requests.append(request)
        return response

    model = Portkey(
        api_key="pk-secret-test-key",
        save=lambda k, v: saved.append((k, v)),
        model="gpt-5.4-mini",
        client=httpx.Client(transport=httpx.MockTransport(send)),
        **options,
    )
    return model, saved, requests


OPENAI_REPLY = {
    "choices": [{"message": {"content": "{}"}}],
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 7,
        "total_tokens": 107,
        "prompt_tokens_details": {"cached_tokens": 64},
    },
}


def test_portkey_sends_its_key_header_and_openai_setting_names():
    model, saved, requests = portkey(httpx.Response(200, json=OPENAI_REPLY))
    assert model.complete([{"role": "user", "content": "JSON"}], actor="agent", json_mode=True)
    request = requests[0]
    assert str(request.url) == "https://api.portkey.ai/v1/chat/completions"
    assert request.headers["x-portkey-api-key"] == "pk-secret-test-key"
    assert "authorization" not in request.headers
    body = json.loads(request.content)
    assert body["model"] == "gpt-5.4-mini" and body["reasoning_effort"] == "low"
    assert body["max_completion_tokens"] == 4096 and body["temperature"] == 0
    assert "max_tokens" not in body and "reasoning" not in body
    assert body["response_format"] == {"type": "json_object"}
    # The record has the request and the endpoint, and neither key nor headers.
    assert saved[0][1]["endpoint"] == str(request.url) and saved[0][1]["request"] == body
    assert "pk-secret-test-key" not in json.dumps(saved)
    assert saved[1][1]["seconds"] >= 0
    # Usage without a cost: tokens are counted, cached ones too, and no cost is invented.
    metrics = model.metrics()
    assert (metrics["prompt_tokens"], metrics["cached_prompt_tokens"]) == (100, 64)
    assert metrics["usage_complete"] and metrics["reported_cost_usd"] is None


def test_portkey_takes_base_url_headers_and_settings_from_its_connection():
    from soteria.settings import Connection

    from benchmarks.tau2_airline.transport import Portkey, make_transport

    requests = []

    def send(request):
        requests.append(request)
        return httpx.Response(200, json=OPENAI_REPLY)

    found = Connection(
        "portkey", "pk-secret-test-key", "https://gateway.example", {"x-portkey-config": "pc-1"}
    )
    model = make_transport(
        "portkey",
        found,
        save=lambda *_: None,
        model="@openai/gpt-5.4-mini",
        temperature=None,
        reasoning_effort=None,
        client=httpx.Client(transport=httpx.MockTransport(send)),
    )
    assert isinstance(model, Portkey)
    model.complete([], actor="agent")
    # A service-root URL gains /v1; the entry's routing header is sent with the key.
    assert str(requests[0].url) == "https://gateway.example/v1/chat/completions"
    assert requests[0].headers["x-portkey-config"] == "pc-1"
    assert requests[0].headers["x-portkey-api-key"] == "pk-secret-test-key"
    body = json.loads(requests[0].content)
    assert "temperature" not in body and "reasoning_effort" not in body
    assert body["model"] == "@openai/gpt-5.4-mini"


def test_a_plain_key_and_an_unknown_provider():
    from benchmarks.tau2_airline.transport import make_transport

    model = make_transport("openrouter", "secret-test-key", save=lambda *_: None)
    assert isinstance(model, OpenRouter)
    assert model.endpoint == "https://openrouter.ai/api/v1/chat/completions"
    assert model.request_headers() == {"Authorization": "Bearer secret-test-key"}
    with pytest.raises(ValueError, match="Unknown provider"):
        make_transport("elsewhere", "k", save=lambda *_: None)


def test_portkey_error_is_named_and_not_retried():
    model, saved, requests = portkey(httpx.Response(400, json={"status": "failure"}))
    with pytest.raises(ProviderError, match="Portkey returned HTTP 400"):
        model.complete([], actor="agent")
    assert len(requests) == 1 and saved[-1][1]["status"] == 400


def test_the_request_gate_learns_how_many_tokens_a_byte_takes():
    messages = [{"role": "user", "content": "word " * 2000}]
    size = len(json.dumps(messages).encode())
    used = size // 5 + 10
    raw = {
        "choices": [{"message": {"content": "{}"}}],
        "usage": {"prompt_tokens": size // 5, "completion_tokens": 10, "total_tokens": used},
    }
    # Before any reply a request is counted by its bytes: this one does not fit.
    first, _, requests = transport(httpx.Response(200, json=raw))
    first.token_limit = size
    with pytest.raises(TokenLimit):
        first.complete(messages, actor="agent")
    assert not requests
    # After one reply the rate is known: a request counts a quarter over a fifth of its bytes.
    second, _, requests = transport(httpx.Response(200, json=raw))
    second.complete(messages, actor="agent")
    assert second.estimate(size) == int(size * (size // 5 / size) * 1.25) + 1 < size // 3
    second.token_limit = 2 * used + size // 5
    second.complete(messages, actor="agent")
    assert len(requests) == 2
    # What is left now is less than the next request by that estimate: it is not sent.
    with pytest.raises(TokenLimit):
        second.complete(messages, actor="agent")
    assert len(requests) == 2 and second.metrics()["total_tokens"] == 2 * used
