"""OpenRouter chat transport with exact request/response capture and no retries."""

import json
from contextlib import contextmanager

import httpx


class ProviderError(RuntimeError):
    pass


class TokenLimit(RuntimeError):
    pass


class OpenRouter:
    def __init__(
        self,
        *,
        api_key,
        save,
        model="openai/gpt-5.4-mini",
        token_limit=250000,
        max_output_tokens=4096,
        client=None,
    ):
        self._api_key = api_key
        self.save, self.model = save, model
        self.token_limit, self.max_output_tokens = token_limit, max_output_tokens
        self.total_tokens = self.prompt_tokens = self.completion_tokens = self.calls = 0
        self.cost = 0.0
        self.cost_available = True
        self.usage_available = True
        self.client = client or httpx.Client(timeout=httpx.Timeout(180, connect=30))

    def close(self):
        self.client.close()

    def complete(self, messages, *, actor, json_mode=False, tools=None):
        if not self.usage_available:
            raise TokenLimit("Previous response did not report usable token accounting")
        remaining = self.token_limit - self.total_tokens
        # Local byte count is a conservative request gate, not reported usage.
        estimated_input = len(json.dumps(messages, ensure_ascii=False).encode())
        if remaining <= estimated_input + 256:
            raise TokenLimit("Insufficient remaining allowance for the next request")
        payload = dict(
            model=self.model,
            messages=messages,
            temperature=0,
            reasoning={"effort": "low"},
            max_tokens=min(self.max_output_tokens, remaining - estimated_input),
        )
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
        self.calls += 1
        number = self.calls
        self.save(
            "model_request",
            dict(
                number=number,
                actor=actor,
                endpoint="https://openrouter.ai/api/v1/chat/completions",
                request=payload,
            ),
        )
        try:
            response = self.client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                json=payload,
                headers={"Authorization": "Bearer " + self._api_key},
            )
        except httpx.HTTPError as exc:
            # Exception type only: a client error string may contain headers.
            self.save(
                "model_error",
                dict(number=number, actor=actor, type=type(exc).__name__, received_response=False),
            )
            self.usage_available = False
            raise ProviderError(f"OpenRouter transport failed: {type(exc).__name__}") from None
        except BaseException as exc:
            self.usage_available = False
            self.save(
                "model_error",
                dict(number=number, actor=actor, type=type(exc).__name__, received_response=False),
            )
            raise
        self.save(
            "model_response",
            dict(number=number, actor=actor, status=response.status_code, body=response.text),
        )
        if response.status_code != 200:
            self.usage_available = False
            raise ProviderError(
                f"OpenRouter returned HTTP {response.status_code}; raw response is saved"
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
            if type(usage.get("cost")) in (int, float):
                self.cost += usage["cost"]
            else:
                self.cost_available = False
            if not value.get("choices"):
                raise ValueError("No completion choice")
        except (ValueError, KeyError, TypeError) as exc:
            self.usage_available = False
            raise ProviderError(f"Invalid OpenRouter response: {exc}") from None
        if self.total_tokens > self.token_limit:
            raise TokenLimit("Reported token allowance exceeded; response was not executed")
        return value

    def metrics(self):
        return dict(
            calls=self.calls,
            total_tokens=self.total_tokens,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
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
