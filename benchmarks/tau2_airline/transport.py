"""Chat-completion transports with exact request/response capture and no retries.

``OpenRouter`` and ``Portkey`` carry the same conversation. They differ in the
endpoint, in the header that holds the key, and in the names of the generation
settings. Keys and headers are never saved.
"""

import json
import re
import time
from contextlib import contextmanager

import httpx


class ProviderError(RuntimeError):
    pass


class TokenLimit(RuntimeError):
    pass


def rate_limit_wait(body, *, default=20.0, longest=90.0):
    """Seconds to wait after a rate limit: the wait the provider names, plus one."""
    match = re.search(r"(?:wait|after|in)\s+(\d+(?:\.\d+)?)\s*s(?:ec|econds?)?\b", body or "")
    seconds = float(match.group(1)) + 1 if match else default
    return min(max(seconds, 1.0), longest)


class OpenRouter:
    name = "OpenRouter"
    rate_limit_retries = 4
    base_url = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        *,
        api_key,
        save,
        model="openai/gpt-5.4-mini",
        token_limit=250000,
        max_output_tokens=4096,
        client=None,
        temperature=0,
        reasoning_effort="low",
        base_url=None,
        headers=None,
    ):
        self._api_key, self._headers = api_key, dict(headers or {})
        self.save, self.model = save, model
        self.token_limit, self.max_output_tokens = token_limit, max_output_tokens
        self.temperature, self.reasoning_effort = temperature, reasoning_effort
        self.endpoint = self.chat_url(base_url or self.base_url)
        self.total_tokens = self.prompt_tokens = self.completion_tokens = self.calls = 0
        self.cached_prompt_tokens = 0
        # The most tokens per byte any request of this conversation was reported to take.
        self.density = None
        self.seconds = 0.0
        self.cost = 0.0
        self.cost_available = True
        self.usage_available = True
        self.client = client or httpx.Client(timeout=httpx.Timeout(180, connect=30))

    @staticmethod
    def chat_url(base):
        return base.rstrip("/") + "/chat/completions"

    def request_headers(self):
        return {**self._headers, "Authorization": "Bearer " + self._api_key}

    def generation(self, limit):
        """Generation settings in this provider's names; ``limit`` caps the output."""
        settings = {}
        if self.temperature is not None:
            settings["temperature"] = self.temperature
        if self.reasoning_effort:
            settings["reasoning"] = {"effort": self.reasoning_effort}
        settings["max_tokens"] = limit
        return settings

    def close(self):
        self.client.close()

    def estimate(self, size):
        """An upper estimate of the tokens a request of ``size`` bytes takes.

        Before any reply the size itself: a request takes no more tokens than
        bytes. After that, the size at the highest rate of tokens per byte
        reported for this conversation, plus a quarter. Counting bytes alone
        overstated a request about four times and ended tasks near 190,000 of
        an allowance of 250,000 (sample runs 20261121g to i, task 35). The
        reported total is still checked after every reply.
        """
        if self.density is None:
            return size
        return min(size, int(size * self.density * 1.25) + 1)

    def complete(self, messages, *, actor, json_mode=False, tools=None):
        if not self.usage_available:
            raise TokenLimit("Previous response did not report usable token accounting")
        remaining = self.token_limit - self.total_tokens
        size = len(json.dumps(messages, ensure_ascii=False).encode())
        estimated_input = self.estimate(size)
        if remaining <= estimated_input + 256:
            raise TokenLimit("Insufficient remaining allowance for the next request")
        payload = dict(
            model=self.model,
            messages=messages,
            **self.generation(min(self.max_output_tokens, remaining - estimated_input)),
        )
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
        self.calls += 1
        number = self.calls
        self.save(
            "model_request",
            dict(number=number, actor=actor, endpoint=self.endpoint, request=payload),
        )
        started = time.monotonic()
        try:
            response = self.client.post(
                self.endpoint, json=payload, headers=self.request_headers()
            )
            # A rate limit (HTTP 429) refuses the request before any token is
            # used, so waiting and sending it again changes no accounting. The
            # refusal is recorded; every other failure is still final.
            for _ in range(self.rate_limit_retries):
                if response.status_code != 429:
                    break
                self.save(
                    "model_rate_limited",
                    dict(number=number, actor=actor, body=response.text[:2000]),
                )
                time.sleep(rate_limit_wait(response.text))
                response = self.client.post(
                    self.endpoint, json=payload, headers=self.request_headers()
                )
        except httpx.HTTPError as exc:
            # Exception type only: a client error string may contain headers.
            self.save(
                "model_error",
                dict(number=number, actor=actor, type=type(exc).__name__, received_response=False),
            )
            self.usage_available = False
            raise ProviderError(f"{self.name} transport failed: {type(exc).__name__}") from None
        except BaseException as exc:
            self.usage_available = False
            self.save(
                "model_error",
                dict(number=number, actor=actor, type=type(exc).__name__, received_response=False),
            )
            raise
        elapsed = time.monotonic() - started
        self.seconds += elapsed
        self.save(
            "model_response",
            dict(
                number=number,
                actor=actor,
                status=response.status_code,
                seconds=round(elapsed, 3),
                body=response.text,
            ),
        )
        if response.status_code != 200:
            self.usage_available = False
            raise ProviderError(
                f"{self.name} returned HTTP {response.status_code}; raw response is saved"
            )
        try:
            value = response.json()
            if "error" in value:
                raise ValueError("Provider returned an error object")
            usage = value["usage"]
            prompt, completion, total = (
                usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            )
            if (
                any(type(n) is not int or n < 0 for n in (prompt, completion, total))
                or total < prompt + completion
            ):
                raise ValueError("Invalid token usage")
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.total_tokens += total
            if size:
                self.density = max(self.density or 0.0, prompt / size)
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            if type(cached) is int:
                self.cached_prompt_tokens += cached
            if type(usage.get("cost")) in (int, float):
                self.cost += usage["cost"]
            else:
                self.cost_available = False
            if not value.get("choices"):
                raise ValueError("No completion choice")
        except (ValueError, KeyError, TypeError) as exc:
            self.usage_available = False
            raise ProviderError(f"Invalid {self.name} response: {exc}") from None
        if self.total_tokens > self.token_limit:
            raise TokenLimit("Reported token allowance exceeded; response was not executed")
        return value

    def metrics(self):
        return dict(
            calls=self.calls,
            total_tokens=self.total_tokens,
            prompt_tokens=self.prompt_tokens,
            cached_prompt_tokens=self.cached_prompt_tokens,
            completion_tokens=self.completion_tokens,
            model_seconds=round(self.seconds, 3),
            usage_complete=self.usage_available,
            reported_cost_usd=self.cost if self.cost_available else None,
        )

    def native_generate(self, *, messages, tools=None, **kwargs):
        """Replace only native UserSimulator's provider call; keep its own logic."""
        from tau2.data_model.message import AssistantMessage, ToolCall
        from tau2.utils.llm_utils import to_litellm_messages

        value = self.complete(
            to_litellm_messages(messages),
            actor="user_simulator",
            tools=[t.openai_schema for t in tools] if tools else None,
        )
        message = value["choices"][0]["message"]
        calls = [
            ToolCall(
                id=c["id"],
                name=c["function"]["name"],
                arguments=json.loads(c["function"]["arguments"]),
            )
            for c in message.get("tool_calls", [])
        ]
        return AssistantMessage(
            role="assistant",
            content=message.get("content"),
            tool_calls=calls or None,
            usage=value.get("usage"),
            cost=value.get("usage", {}).get("cost"),
            raw_data=value,
        )


class Portkey(OpenRouter):
    """Portkey's OpenAI-compatible gateway.

    The key goes in ``x-portkey-api-key``. The model is the ID the Portkey account
    routes: a name its configuration maps, or ``@provider-slug/model``. Settings
    use OpenAI's names; a response carries token usage and no cost.
    """

    name = "Portkey"
    base_url = "https://api.portkey.ai/v1"

    @staticmethod
    def chat_url(base):
        base = base.rstrip("/")
        # A service-root URL is accepted, as in the prototype's settings.
        return (base if base.endswith("/v1") else base + "/v1") + "/chat/completions"

    def request_headers(self):
        return {**self._headers, "x-portkey-api-key": self._api_key}

    def generation(self, limit):
        settings = {}
        if self.temperature is not None:
            settings["temperature"] = self.temperature
        if self.reasoning_effort:
            settings["reasoning_effort"] = self.reasoning_effort
        # GPT-5 and o-series models take this name; it includes reasoning tokens.
        settings["max_completion_tokens"] = limit
        return settings


def make_transport(provider, credentials, **options):
    """The transport of ``provider``. ``credentials`` is a key or a settings ``Connection``."""
    # Looked up here, so a test can replace a class on this module.
    classes = {"openrouter": OpenRouter, "portkey": Portkey}
    if provider not in classes:
        raise ValueError(f"Unknown provider {provider!r}; expected one of {sorted(classes)}")
    extra = {}
    if getattr(credentials, "base_url", None):
        extra["base_url"] = credentials.base_url
    if getattr(credentials, "headers", None):
        extra["headers"] = dict(credentials.headers)
    return classes[provider](
        api_key=getattr(credentials, "api_key", credentials), **extra, **options
    )


@contextmanager
def native_user_transport(transport):
    # The suite runs sequentially in one dedicated process. No global patch is
    # shared across threads or simultaneous user simulators.
    import tau2.user.user_simulator as module

    original = module.generate
    module.generate = transport.native_generate
    try:
        yield
    finally:
        module.generate = original
