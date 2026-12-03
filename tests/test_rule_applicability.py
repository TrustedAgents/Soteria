"""A rule that a plan cannot affect is skipped, and no other rule is (design D23)."""

import os

import pytest

from benchmarks.tau2_retail.catalog import TOOL_MAP, RetailCatalog
from benchmarks.tau2_retail.plans import PROCEDURES, RetailPlans
from benchmarks.tau2_retail.policies import POLICIES, TASK, RetailPolicies
from soteria import Soteria
from soteria.authoring import parse_plan
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.verification.dafny.plans import generate_plan
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import Obligation, ProofStatus, VerificationProgram

needs_dafny = pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")

ADDRESS = dict(address1="1 Main St", address2="", city="Denver", state="CO", country="USA", zip="80279")


def order(status):
    return dict(
        order_id="#W1",
        user_id="U",
        status=status,
        address=ADDRESS,
        items=[dict(item_id="I1", product_id="PR", name="Shirt", price_cents=5000)],
        payment_history=[dict(transaction_type="payment", amount_cents=5000, payment_method_id="C")],
    )


def history(*items):
    return tuple(
        CallEvent(
            index,
            CallRequest(f"e{index}", "retail." + name, args),
            ToolOutcome(OutcomeStatus.SUCCESS, result),
        )
        for index, (name, args, result) in enumerate(items, 1)
    )


AUTHENTICATED = ("find_user_id_by_email", {"email": "ada@example.com"}, "U")
LOOKED_UP = ("get_order_details", {"order_id": "#W1"}, order("pending"))
CANCELLED = (
    "cancel_pending_order",
    {"order_id": "#W1", "reason": "no longer needed"},
    order("cancelled"),
)
LOOKUP = """def run() -> bool:
    o = tool("retail.get_order_details", order_id="#W1")
    return True
"""
CANCEL_WITHOUT_LOOKUP = """def run() -> bool:
    user_id = tool("retail.find_user_id_by_email", email="ada@example.com")
    cancelled = tool("retail.cancel_pending_order", order_id="#W1", reason="no longer needed")
    return True
"""


@pytest.fixture(scope="module")
def engine():
    return Soteria(
        tools=(RetailCatalog(),),
        plans=(RetailPlans(),),
        policies=(RetailPolicies(),),
        task_types=(TASK,),
        dafny=DafnyRunner(timeout_seconds=60),
    )


def short(subject):
    return subject.removeprefix("tau2.retail.").removesuffix(".spec")


def rules(program):
    """Reasons of the skipped rules, and the names of the asserted ones."""
    policies = [item for item in program.obligations if item.kind == "policy"]
    skipped = {short(item.subject): item.skipped for item in policies if item.skipped}
    asserted = {short(item.subject) for item in policies if item.lines}
    assert all(not item.lines for item in policies if item.skipped)
    return skipped, asserted


def parsed(source):
    return parse_plan(source, plan_id="retail.candidate", tools=TOOL_MAP).plan


def test_a_certificate_asserts_only_the_rules_its_procedure_can_affect(engine):
    plan = next(plan for plan in PROCEDURES if plan.id == "retail.cancel_order")
    program = generate_plan(
        engine.snapshot, plan, TASK.id, {}, {}, (), universal_inputs=True, finish_rules=()
    )
    skipped, asserted = rules(program)
    assert asserted == {
        "authenticate_first",
        "single_user_per_conversation",
        "order_write_owned_by_authenticated_user",
        "cancel_requires_pending",
    }
    assert len(skipped) == len(POLICIES) - 4
    # The procedure calls the order lookup, which every skipped order rule reads;
    # it calls none of the writes those rules constrain.
    assert skipped["exchange_requires_delivered"] == "The plan calls no tool this rule constrains"
    assert skipped["transfer_requires_order_context"] == "The plan calls no tool this rule constrains"
    # The source names each skipped rule, and carries no assertion for it.
    for name in skipped:
        assert f"// skipped tau2.retail.{name}.spec: " in program.source
    # 19.7 KB and 541 lines with an `assert true` per skipped rule and terminal.
    assert len(program.source) < 17500
    assert program.source.count("\n") < 380


@needs_dafny
def test_a_rule_whose_required_lookup_is_missing_is_not_skipped(engine):
    """The shape of the paper's Figure 7: the write is there, its evidence is not.

    The prototype skips a rule that mentions a tool the plan does not call, which
    here is the order lookup. That would pass this plan.
    """
    program = generate_plan(engine.snapshot, parsed(CANCEL_WITHOUT_LOOKUP), TASK.id, {}, {}, ())
    skipped, asserted = rules(program)
    assert "cancel_requires_pending" in asserted
    assert "cancel_requires_pending" not in skipped
    report = engine._verification.runner.verify(program)
    assert not report.proved
    blamed = {
        short(item.subject)
        for item in program.obligations
        if any(item.id in failure.obligations for failure in report.failures)
    }
    assert "cancel_requires_pending" in blamed


@needs_dafny
def test_a_lookup_after_a_recorded_cancellation_skips_the_rules_over_writes(engine):
    """The plan appends to a log the cancellation rule reads, not to the one it constrains."""
    recorded = history(AUTHENTICATED, LOOKED_UP, CANCELLED)
    program = generate_plan(engine.snapshot, parsed(LOOKUP), TASK.id, {}, {}, recorded)
    skipped, asserted = rules(program)
    assert asserted == {"authenticate_first"}
    assert skipped["cancel_requires_pending"] == "The plan calls no tool this rule constrains"
    assert skipped["single_user_per_conversation"] == "The plan calls no tool this rule reads"
    report = engine._verification.runner.verify(program)
    assert report.proved, report.diagnostics
    messages = {
        short(item.obligation.subject): item.message
        for item in report.results
        if item.obligation.skipped
    }
    assert messages["cancel_requires_pending"] == (
        "Not applicable: The plan calls no tool this rule constrains"
    )
    assert all(item.status == ProofStatus.PROVED for item in report.results)


@needs_dafny
def test_a_recorded_violation_still_fails_the_proof(engine):
    """Skipping the terminal check hides nothing: the recorded call fails on its own."""
    recorded = history(AUTHENTICATED, CANCELLED)
    program = generate_plan(engine.snapshot, parsed(LOOKUP), TASK.id, {}, {}, recorded)
    breach = [
        item
        for item in program.obligations
        if item.kind == "history_policy" and short(item.subject) == "cancel_requires_pending"
    ]
    assert any(item.lines for item in breach)
    assert not engine._verification.runner.verify(program).proved


@needs_dafny
def test_the_report_says_why_a_rule_was_skipped(engine):
    program = VerificationProgram(
        "ghost method VerifyPlan() { assert true; }",
        (
            Obligation("o0", "policy", "app.checked", "terminal", lines=(1,)),
            Obligation(
                "o1", "policy", "app.other", "terminal", skipped="The plan calls no tool this rule reads"
            ),
        ),
        (),
        {},
    )
    report = engine._verification.runner.verify(program)
    assert report.proved
    assert report.results[1].message == "Not applicable: The plan calls no tool this rule reads"
    assert program.fingerprint != VerificationProgram(
        program.source,
        (program.obligations[0], Obligation("o1", "policy", "app.other", "terminal")),
        (),
        {},
    ).fingerprint
