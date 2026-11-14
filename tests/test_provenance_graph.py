"""Shared derivations must remain compact without losing exact source authority."""

from dataclasses import replace

import pytest
from test_evidence_resolution import EVENT, TOOLS, WRITE

from soteria.authoring import Operation, Operator, Record, Variable, literal
from soteria.language.values import dumps, freeze, loads
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.evidence import EvidenceError, resolve_evidence
from soteria.runtime.lineage import argument_origins
from soteria.runtime.provenance import (
    EvidenceExpression,
    ResultReference,
    compose_evidence,
    evidence_data,
    evidence_from_data,
)


def doubling(count):
    recipe = EvidenceExpression.from_result("read", ("count",))
    for _ in range(count):
        recipe = compose_evidence(
            Operation(Operator.ADD, (Variable("x"), Variable("x"))), {"x": recipe}
        )
    return recipe


def test_doubling_derivations_have_linear_serialized_growth_and_exact_lineage():
    sizes = []
    for count in (6, 12, 24):
        recipe = doubling(count)
        encoded = dumps(evidence_data(recipe))
        sizes.append(len(encoded))
        assert resolve_evidence(recipe, TOOLS, (EVENT,)).value == 7 * 2**count
        assert evidence_from_data(loads(encoded)) == recipe
        wrapped = compose_evidence(Record((("count", Variable("x")),)), {"x": recipe})
        origins = argument_origins(wrapped, ("count",))
        assert len(origins) == 1
        assert origins[0].source == ResultReference("read", ("count",))
        assert set(origins[0].transformations) == {Operator.ADD}
    assert sizes[1] < 3 * sizes[0]
    assert sizes[2] < 3 * sizes[1]
    assert sizes[2] < 20000


def test_shared_graph_rechecks_freshness_at_each_history_cutoff():
    recipe = doubling(12)
    write = CallEvent(2, CallRequest("write", WRITE.id, {}), ToolOutcome(OutcomeStatus.UNCERTAIN))
    with pytest.raises(EvidenceError, match="invalidated"):
        resolve_evidence(recipe, TOOLS, (EVENT, write))
    assert resolve_evidence(recipe, TOOLS, (EVENT, write), as_of=1).value == 7 * 2**12
    assert resolve_evidence(recipe, TOOLS, (EVENT, write), fresh=False).value == 7 * 2**12


@pytest.mark.parametrize(
    "nodes",
    (
        (("a", Variable("a")),),
        (("a", Variable("b")), ("b", literal(1))),
        (("a", Variable("missing")),),
        (("a", literal(1)), ("a", literal(2))),
        (("unused", literal(1)), ("a", literal(2))),
    ),
)
def test_malformed_graphs_cannot_introduce_unchecked_node_references(nodes):
    with pytest.raises(ValueError):
        EvidenceExpression(Variable("a"), computations=nodes)


def test_unused_graph_source_and_unknown_encoding_are_rejected():
    with pytest.raises(ValueError, match="unused source"):
        EvidenceExpression(
            Variable("a"), (("source", ResultReference("read")),), (("a", literal(1)),)
        )
    data = dict(evidence_data(doubling(3)))
    data["format"] = "forged.graph"
    with pytest.raises(ValueError, match="format"):
        evidence_from_data(freeze(data))


def test_distinct_calls_and_fields_stay_distinct_through_shared_computations():
    left = doubling(3)
    right = EvidenceExpression.from_result("other", ("count",))
    combined = compose_evidence(
        Record((("left", Variable("a")), ("right", Variable("b")))), {"a": left, "b": right}
    )
    assert argument_origins(combined, ("left",))[0].source.call_id == "read"
    assert argument_origins(combined, ("right",))[0].source.call_id == "other"


def test_shared_graph_session_checkpoint_replays_full_values_and_origins():
    from types import SimpleNamespace

    from test_evidence_resolution import READ

    from soteria import Soteria, TaskType
    from soteria.authoring import (
        Binding,
        Call,
        Field,
        PlanDefinition,
        Primitive,
        RecordType,
        State,
        Terminal,
        Transition,
    )
    from soteria.guidance.rendering import apply_guidance
    from soteria.runtime.replay import replay_session

    send = replace(WRITE, id="app.send", parameters=RecordType((("count", Primitive.INT),)))
    updates = (Binding("x", Field(Variable("record"), "count")),) + tuple(
        Binding("x", Operation(Operator.ADD, (Variable("x"), Variable("x")))) for _ in range(12)
    )
    plan = PlanDefinition(
        "app.graph",
        "read",
        (
            State(
                "read",
                (Transition("read", "send", action=Call(READ.id, bind="record"), updates=updates),),
            ),
            State(
                "send",
                (
                    Transition(
                        "send", "done", action=Call(send.id, (Binding("count", Variable("x")),))
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("record", READ.result), ("x", Primitive.INT))),
    )
    catalog = SimpleNamespace(namespace="app.tools", version="1", types=(), tools=(READ, send))
    run = Soteria(tools=(catalog,), task_types=(TaskType("app.task"),)).start_session(
        "app.task", {}
    )
    run.install_unverified_plan(plan, {})
    ticket = run.before_call(EVENT.request).ticket
    run.after_call(ticket, EVENT.outcome)
    guidance = run.guidance()
    request = run.action_request(
        apply_guidance(None, guidance)["actions"][0]["id"], "send", guidance.cursor
    )
    assert request.derivation.computations
    assert request.arguments["count"] == 7 * 2**12
    ticket = run.before_call(request).ticket
    run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS))
    restored = replay_session(run.snapshot, run.checkpoint(), task_type="app.task")
    assert restored.frontier == run.frontier and restored.history == run.history
    assert restored.before_finish().allowed


def test_quantified_bindings_cannot_shadow_shared_computation_names():
    from soteria.authoring import Primitive, Quantifier, QuantifierKind
    from soteria.language.types import SequenceType

    first = doubling(2)
    second = EvidenceExpression(
        Quantifier(
            QuantifierKind.ALL,
            "_computation0",
            literal((1,), SequenceType(Primitive.INT)),
            Operation(Operator.EQ, (Variable("_computation0"), literal(1))),
        )
    )
    recipe = compose_evidence(
        Record((("number", Variable("a")), ("flag", Variable("b")))), {"a": first, "b": second}
    )
    assert resolve_evidence(recipe, TOOLS, (EVENT,)).value == freeze({"number": 28, "flag": True})


def test_legacy_tree_recipes_remain_readable_but_old_checkpoint_semantics_are_rejected():
    from test_session_guidance import session

    from soteria.runtime.checkpoints import SessionCheckpoint

    # Use the established serializer for the exact legacy expression spelling.
    legacy = dict(evidence_data(EvidenceExpression.from_result("read", ("count",))))
    assert "format" not in legacy
    assert resolve_evidence(evidence_from_data(freeze(legacy)), TOOLS, (EVENT,)).value == 7
    _, run, _ = session()
    checkpoint = dict(run.checkpoint().data)
    checkpoint["format"] = "soteria.session.v4"
    with pytest.raises(ValueError, match="Incompatible"):
        SessionCheckpoint(freeze(checkpoint))
