from types import SimpleNamespace as NS

import pytest
from test_agent_runner import session

from benchmarks.model_provider import ResponsesProvider, compact_prompt, decode_decision
from soteria.agent import Agent, StopReason
from soteria.agent.protocol import AgentLimits, Finish, ModelResponseError, Retrieve, SelectAction
from soteria.telemetry import TokenUsage


def message(text, *, phase="final_answer", status="completed"):
    return NS(
        type="message",
        phase=phase,
        status=status,
        content=[NS(type="output_text", text=text)],
    )


class Client:
    def __init__(self, **overrides):
        self.response = NS(
            **(
                {
                    "id": "test-response",
                    "model": "test-model",
                    "status": "completed",
                    "output": [message(overrides.get("output_text", '{"finish":true}'))],
                    "output_text": '{"finish":true}',
                    "usage": NS(
                        input_tokens=100,
                        output_tokens=70,
                        input_tokens_details=NS(cached_tokens=60),
                        output_tokens_details=NS(reasoning_tokens=50),
                        total_tokens=170,
                    ),
                }
                | overrides
            )
        )
        self.requests, self.options = [], []
        self.responses = self

    def with_options(self, **options):
        self.options.append(options)
        return self

    def create(self, **request):
        self.requests.append(request)
        if request["text"]["format"]["type"] == "json_object":
            messages = request["input"]
            contents = (
                [messages]
                if isinstance(messages, str)
                else [message["content"] for message in messages]
            )
            if not any("json" in content.lower() for content in contents):
                raise ValueError("JSON mode requires a JSON instruction in the input messages")
        return self.response


def test_all_reported_output_including_reasoning_and_cached_subset_is_preserved():
    client = Client()
    provider = ResponsesProvider(client, "test-model", render=lambda obs: "current")
    response = provider.decide(NS(remaining_model_tokens=200))
    assert isinstance(response.decision, Finish)
    assert response.usage == TokenUsage(100, 70, 60)
    request = client.requests[0]
    assert request["max_output_tokens"] == 200
    assert request["truncation"] == "disabled" and request["store"] is False
    assert client.options == [{"max_retries": 0}]
    assert "previous_response_id" not in request


def test_json_mode_instruction_is_in_input_once_and_separate_from_observed_data():
    client = Client()
    provider = ResponsesProvider(client, "test-model", render=lambda obs: "current")
    provider.decide(NS(remaining_model_tokens=200))
    request = client.requests[0]
    instructions, data = request["input"]
    assert instructions["role"] == "developer" and "JSON" in instructions["content"]
    assert data == {"role": "user", "content": "current"}
    assert "instructions" not in request
    assert provider.exchanges[0]["request"] == request


def test_failed_requests_keep_exact_input_without_serializing_client_credentials():
    class FailingClient(Client):
        api_key = "fixture-secret"

        def create(self, **request):
            raise RuntimeError("fixture-secret")

    provider = ResponsesProvider(FailingClient(), "test-model", render=lambda obs: "saved prompt")
    with pytest.raises(RuntimeError):
        provider.decide(NS(remaining_model_tokens=200))
    assert provider.exchanges[0]["request"]["input"][1]["content"] == "saved prompt"
    assert provider.exchanges[0]["error"] == {"type": "RuntimeError"}
    assert "fixture-secret" not in str(provider.exchanges)


def test_raw_provider_response_is_saved_before_decoding_can_fail():
    client = Client(output_text="invalid")
    client.response.model_dump = lambda **kwargs: {"id": "raw-response", "output": ["invalid"]}
    provider = ResponsesProvider(client, "test-model", render=lambda obs: "saved prompt")
    with pytest.raises(ModelResponseError):
        provider.decide(NS(remaining_model_tokens=200))
    assert provider.exchanges[0]["response"]["output"] == ["invalid"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"status": "incomplete"},
        {"output_text": "invalid"},
        {"output_text": '{"finish":true,"ignored":"field"}'},
        {"output": [NS(type="message", status="completed", content=[NS(type="refusal")])]},
    ],
)
def test_unusable_responses_retain_usage_in_failed_agent_attempt(overrides):
    engine, run, sent = session()
    client = Client(**overrides)
    result = Agent(engine, ResponsesProvider(client, "test-model")).run(run)
    assert result.reason == StopReason.ERROR
    assert result.metrics.model_calls[0].usage == TokenUsage(100, 70, 60)
    assert len(client.requests) == 1 and run.history == () and sent == []


def test_absent_usage_is_explicit_and_prevents_agent_execution():
    engine, run, _ = session()
    result = Agent(engine, ResponsesProvider(Client(usage=None), "test-model")).run(run)
    assert result.reason == StopReason.USAGE_UNAVAILABLE
    assert result.metrics.model_calls[0].usage is None
    assert not run.history


def test_malformed_usage_is_not_replaced_with_an_estimate():
    provider = ResponsesProvider(Client(usage=NS(input_tokens=100)), "test-model")
    with pytest.raises(ModelResponseError) as caught:
        provider.decide(NS(remaining_model_tokens=500, task_type="test", view={}, feedback=None))
    assert caught.value.usage is None


@pytest.mark.parametrize(
    "source",
    [
        "[]",
        '{"finish":1}',
        '{"retrieve":"task","path":"abc"}',
        '{"retrieve":"task","offset":true}',
        '{"retrieve":"task","limit":0}',
        '{"retrieve":"task","select_action":"a"}',
        '{"select_plan":"p"}',
        '{"select_action":"a","select_action":"b"}',
    ],
)
def test_wire_decisions_reject_ambiguous_or_malformed_commands(source):
    with pytest.raises((TypeError, ValueError)):
        decode_decision(source)


def test_valid_retrieval_and_action_commands():
    assert decode_decision('{"select_action":"a"}') == SelectAction("a")
    assert decode_decision('{"retrieve":"task","path":["items",0],"limit":1}') == Retrieve(
        "task", ("items", 0), limit=1
    )


def test_stateless_prompt_sends_reconstructed_view_without_stale_delta():
    prompt = compact_prompt(NS(task_type="test", view={"actions": []}, feedback=None))
    assert '"view":{"actions":[]}' in prompt and '"guidance"' not in prompt


def test_identical_final_messages_authorize_only_one_actual_call():
    engine, run, _ = session()
    client = Client(
        output=[message('{"select_action":"a1"}'), message('{ "select_action": "a1" }')]
    )
    provider = ResponsesProvider(client, "test-model")
    result = Agent(engine, provider, limits=AgentLimits(turns=1)).run(run)
    assert len(run.history) == 1 and result.metrics.tool_calls == 1
    assert len(result.metrics.model_calls) == 1
    assert result.metrics.model_calls[0].usage == TokenUsage(100, 70, 60)
    assert len(provider.responses[0]["messages"]) == 2


def test_commentary_is_not_a_decision_and_legacy_unphased_output_is_supported():
    provider = ResponsesProvider(
        Client(
            output=[
                message("Not a command", phase="commentary"),
                message('{"finish":true}', phase=None),
            ]
        ),
        "test-model",
        render=lambda obs: "current",
    )
    assert isinstance(provider.decide(NS(remaining_model_tokens=200)).decision, Finish)


@pytest.mark.parametrize(
    "messages",
    [
        [message('{"finish":true}'), message('{"select_action":"a1"}')],
        [
            message('{"submit_decision":"a1","result":false}'),
            message('{"submit_decision":"a1","result":0}'),
        ],
        [message('{"finish":true}', phase="commentary")],
        [message('{"finish":true}', status="incomplete")],
        [message('{"finish":true}', phase="unknown")],
        [NS(type="message", content=[])],
        [],
    ],
)
def test_ambiguous_or_missing_final_decisions_preserve_usage_without_execution(messages):
    engine, run, _ = session()
    result = Agent(engine, ResponsesProvider(Client(output=messages), "test-model")).run(run)
    assert result.reason == StopReason.ERROR and run.history == ()
    assert result.metrics.model_calls[0].usage == TokenUsage(100, 70, 60)
