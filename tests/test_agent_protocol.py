import pytest

from soteria.agent.protocol import (
    AgentLimits,
    AgentObservation,
    DecisionResponse,
    ProposeCall,
    Retrieve,
)
from soteria.guidance.rendering import Guidance
from soteria.language.values import freeze


def test_model_proposals_freeze_arguments_without_authorizing_execution():
    arguments = {"items": [1]}
    decision = ProposeCall("app.tool", arguments)
    arguments["items"].append(2)
    assert decision.arguments == freeze({"items": [1]})
    assert DecisionResponse(decision).usage is None


def test_observation_prompt_does_not_duplicate_the_reconstructed_view():
    guidance = Guidance("one", freeze({"kind": "delta", "set": {}}), 1)
    observation = AgentObservation("app.task", guidance, freeze({"large": "x" * 10000}))
    assert "large" not in observation.prompt
    assert "task_ref" in observation.prompt


def test_unknown_decisions_and_unbounded_effort_are_not_silently_accepted():
    with pytest.raises(TypeError):
        DecisionResponse("I already called the tool")
    with pytest.raises(ValueError):
        AgentLimits(turns=0)
    with pytest.raises(ValueError):
        AgentLimits(model_tokens=-1)
    with pytest.raises(TypeError):
        Retrieve("data", path=(True,))
