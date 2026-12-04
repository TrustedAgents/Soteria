"""Each retail procedure, verified by real Dafny against the retail specifications."""

import os

import pytest

from benchmarks.tau2_retail import plans
from benchmarks.tau2_retail.catalog import TOOL_MAP, RetailCatalog
from benchmarks.tau2_retail.plans import PROCEDURES, RetailPlans
from benchmarks.tau2_retail.policies import TASK, RetailPolicies
from soteria import Soteria
from soteria.authoring import parse_plan
from soteria.verification.dafny.plans import generate_plan
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.summaries import SummaryCache

pytestmark = pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")

WHO = dict(email="ada@example.com", first_name="", last_name="", zip="")
ADDRESS = dict(address1="2 Oak Ave", address2="", city="Boston", state="MA", country="USA", new_zip="02108")
# One concrete use of each procedure, as a session proposes it.
USES = {
    "cancel_order": dict(order_id="#W1", reason="no longer needed"),
    "modify_order_address": dict(order_id="#W1", **ADDRESS),
    "modify_order_payment": dict(order_id="#W1", payment_method_id="gift_card_1"),
    "modify_order_items": dict(
        order_id="#W1",
        product_id="P1",
        item_ids=["I1", "I2"],
        new_item_ids=["N1", "N2"],
        payment_method_id="paypal_1",
    ),
    "return_order": dict(order_id="#W1", item_ids=["I1", "I2"], payment_method_id="gift_card_1"),
    "exchange_order": dict(
        order_id="#W1",
        product_id="P1",
        item_ids=["I1"],
        new_item_ids=["N1"],
        payment_method_id="credit_card_1",
    ),
    "modify_user_address": ADDRESS,
}


def _products(count, payment):
    return dict(
        order_id="#W1",
        product_ids=[f"P{k}" for k in range(1, count + 1)],
        item_ids=[f"I{k}" for k in range(1, count + 1)],
        new_item_ids=[f"N{k}" for k in range(1, count + 1)],
        payment_method_id=payment,
    )


USES.update(
    {
        f"{name}_{count}_products": _products(count, payment)
        for name, payment in (("modify_order_items", "paypal_1"), ("exchange_order", "credit_card_1"))
        for count in plans.PRODUCT_COUNTS
    }
)
# Proved once for every input, the ones with item lists of unknown length
# included.
CERTIFIED = tuple(USES)
# A concrete use expands its known lists item by item, which grows quickly with
# the number of products: four products did not prove in 120 s. A use is admitted
# from the certificate, so only the smallest multi-product use is proved here.
CONCRETE = tuple(name for name in USES if not name.endswith(("_3_products", "_4_products")))


@pytest.fixture(scope="module")
def engine():
    return Soteria(
        tools=(RetailCatalog(),),
        plans=(RetailPlans(),),
        policies=(RetailPolicies(),),
        task_types=(TASK,),
        dafny=DafnyRunner(timeout_seconds=60),
    )


def verify(engine, plan, bindings):
    runner = engine._verification.runner
    report = runner.verify(generate_plan(engine.snapshot, plan, TASK.id, bindings, {}, ()))
    obligations = {item.id: item for item in report.program.obligations}
    blamed = {
        obligations[identifier].subject.removeprefix("tau2.retail.").removesuffix(".spec")
        for failure in report.failures
        for identifier in failure.obligations
    }
    return report.proved, blamed


def test_library_registers_one_procedure_for_each_kind_of_change():
    assert [plan.id for plan in PROCEDURES] == ["retail." + name for name in USES]
    assert all(plan.contract.has_effect for plan in PROCEDURES)


@pytest.mark.parametrize("name", CONCRETE)
def test_procedure_is_proved_for_a_concrete_use(engine, name):
    plan = next(plan for plan in PROCEDURES if plan.id == "retail." + name)
    proved, blamed = verify(engine, plan, {**WHO, **USES[name]})
    assert proved, blamed
    by_name = dict(email="", first_name="Ada", last_name="Byron", zip="80279")
    proved, blamed = verify(engine, plan, {**by_name, **USES[name]})
    assert proved, blamed


@pytest.mark.parametrize("name", CERTIFIED)
def test_procedure_is_certified_for_every_input(engine, name):
    plan = next(plan for plan in PROCEDURES if plan.id == "retail." + name)
    cache = SummaryCache(engine.snapshot, engine._verification.runner)
    summary = cache.certify(plan, TASK.id, {})
    assert summary is not None and summary.complete
    # The certificate includes the return contract and the effect clause.
    assert summary.effect is not None and plan.contract.has_effect


def test_a_certified_item_procedure_is_admitted_without_a_verifier_run(engine, monkeypatch):
    """What the certificate buys: later uses cost a precondition check, not a proof."""
    service, runner = engine._verification, engine._verification.runner
    plan = next(plan for plan in PROCEDURES if plan.id == "retail.exchange_order")
    assert service.verify(plan, TASK.id, {**WHO, **USES["exchange_order"]}, {}).report.proved
    runs, verify = [], runner.verify
    monkeypatch.setattr(runner, "verify", lambda program: runs.append(program) or verify(program))
    two = {**WHO, **USES["exchange_order"], "item_ids": ["I1", "I2"], "new_item_ids": ["N1", "N2"]}
    admitted = service.verify(plan, TASK.id, two, {})
    assert admitted.report.proved and not runs
    assert admitted.report.program.source_map["admission"]["kind"] == "certified_library_plan"
    refused = service.verify(plan, TASK.id, {**two, "order_id": ""}, {})
    assert not refused.report.proved and not runs


def test_a_change_across_products_is_admitted_and_a_wrong_count_is_refused(engine, monkeypatch):
    service, runner = engine._verification, engine._verification.runner
    plan = next(plan for plan in PROCEDURES if plan.id == "retail.exchange_order_3_products")
    use = {**WHO, **USES["exchange_order_3_products"]}
    assert service.verify(plan, TASK.id, use, {}).report.proved
    runs, verify = [], runner.verify
    monkeypatch.setattr(runner, "verify", lambda program: runs.append(program) or verify(program))
    six = {**use, "item_ids": [f"I{k}" for k in range(6)], "new_item_ids": [f"N{k}" for k in range(6)]}
    admitted = service.verify(plan, TASK.id, six, {})
    assert admitted.report.proved and not runs
    # Two products where the procedure reads three: its precondition fails, before
    # any call is made.
    refused = service.verify(plan, TASK.id, {**use, "product_ids": ["P1", "P2"]}, {})
    assert not refused.report.proved and not runs


# Each change removes one test from a procedure. The rule it guarded is unproved.
MUTATIONS = [
    (
        "cancel_order",
        plans.CANCEL_SOURCE,
        '    if o.user_id == user_id:\n',
        '    if o.user_id != "":\n',
        {"order_write_owned_by_authenticated_user"},
    ),
    (
        "cancel_order",
        plans.CANCEL_SOURCE,
        'if o.status == "pending":\n',
        'if o.status != "":\n',
        {"cancel_requires_pending"},
    ),
    (
        "modify_order_payment",
        plans.PAYMENT_SOURCE,
        "if all(p.payment_method_id != payment_method_id for p in o.payment_history):\n",
        'if o.status == "pending":\n',
        {"modify_payment_differs_from_original"},
    ),
    (
        "modify_order_payment",
        plans.PAYMENT_SOURCE,
        "m.balance_cents >= p.amount_cents",
        "m.balance_cents >= 0",
        {"modify_payment_in_profile_and_covered"},
    ),
    (
        "return_order",
        plans.RETURN_SOURCE,
        "if any(p.payment_method_id == payment_method_id for p in o.payment_history):\n",
        'if payment_method_id != "":\n',
        {"return_refund_to_original_or_gift_card"},
    ),
    (
        "return_order",
        plans.RETURN_SOURCE,
        "    if all(any(i.item_id == x for i in o.items) for x in item_ids):\n",
        '    if o.status == "delivered":\n',
        {"return_items_from_order"},
    ),
    (
        "exchange_order",
        plans.EXCHANGE_SOURCE,
        "any(v.item_id == x and v.available for v in p.variants)",
        "any(v.item_id == x for v in p.variants)",
        {"exchange_same_product_available"},
    ),
    (
        "exchange_order_2_products",
        plans.PRODUCTS_SOURCES["exchange", 2],
        "any(v.item_id == x and v.available for v in p.variants)",
        "any(v.item_id == x for v in p.variants)",
        {"exchange_same_product_available"},
    ),
    (
        "modify_order_items_2_products",
        plans.PRODUCTS_SOURCES["modify", 2],
        "if all(any(any(i.item_id == y and i.product_id == p.product_id for i in o.items) for y in item_ids) for p in ps):\n",
        "if len(ps) >= 1:\n",
        {"modify_items_same_product_available"},
    ),
    (
        "modify_order_items",
        plans.ITEMS_SOURCE,
        "if any(m.payment_method_id == payment_method_id for m in u.payment_methods):\n",
        'if payment_method_id != "":\n',
        {"modify_items_payment_from_order_or_profile"},
    ),
    (
        "modify_user_address",
        plans.USER_ADDRESS_SOURCE,
        "user_id=user_id, address1",
        'user_id="someone_else", address1',
        {"user_access_is_authenticated_user"},
    ),
]


@pytest.mark.parametrize(
    "name,source,old,new,rules", MUTATIONS, ids=[f"{m[0]}:{sorted(m[4])[0]}" for m in MUTATIONS]
)
def test_a_procedure_without_one_of_its_tests_is_rejected_on_that_rule(
    engine, name, source, old, new, rules
):
    # Both authentication branches hold a copy of the body.
    assert source.count(old) == 2
    weakened = parse_plan(
        source.replace(old, new), plan_id="retail.weakened", tools=TOOL_MAP, types=plans.TYPES
    ).plan
    proved, blamed = verify(engine, weakened, {**WHO, **USES[name]})
    assert not proved
    assert rules <= blamed, blamed


def test_a_plan_that_skips_authentication_is_rejected(engine):
    source = '''def run() -> bool:
    o = tool("retail.get_order_details", order_id="#W1")
    if o.status == "pending":
        cancelled = tool("retail.cancel_pending_order", order_id="#W1", reason="no longer needed")
    return True
'''
    plan = parse_plan(source, plan_id="retail.unauthenticated", tools=TOOL_MAP).plan
    proved, blamed = verify(engine, plan, {})
    assert not proved
    # With no identity lookup the rule is plainly false, and the verifier reports
    # the first such assertion on a path.
    assert "authenticate_first" in blamed
    assert "cancel_requires_pending" not in blamed


def test_a_repeated_identity_lookup_is_named_and_the_recorded_user_proves(engine):
    """A segment that authenticates again cannot prove every lookup returns one user.

    The repair the feedback points to, using the recorded user id, proves.
    """
    from soteria.language.values import freeze, thaw
    from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
    from soteria.verification.reports import failure_diagnostics

    request = CallRequest("c1", "retail.find_user_id_by_email", freeze({"email": "ada@example.com"}))
    history = (CallEvent(1, request, ToolOutcome(OutcomeStatus.SUCCESS, "ada_1")),)

    def check(body):
        source = f"def run() -> bool:\n{body}    return True\n"
        plan = parse_plan(source, plan_id="retail.segment", tools=TOOL_MAP).plan
        runner = engine._verification.runner
        report = runner.verify(generate_plan(engine.snapshot, plan, TASK.id, {}, {}, history))
        policies = engine.snapshot.applicable_policies(TASK.id)
        failures = failure_diagnostics(report, policies, plans={plan.id: plan}, history=history)
        return report.proved, thaw(failures)

    proved, failures = check(
        '    u = tool("retail.find_user_id_by_email", email="ada@example.com")\n'
        '    p = tool("retail.get_user_details", user_id=u)\n'
    )
    assert not proved
    (entry,) = [f for f in failures if f["subject"].endswith("single_user_per_conversation.spec")]
    assert entry["repeats_event"] == 1 and entry["source_line"] == 2
    proved, failures = check('    p = tool("retail.get_user_details", user_id="ada_1")\n')
    assert proved, failures


CHANGE = 'tool("retail.modify_pending_order_items", order_id="#W1", item_ids=["I1"], new_item_ids=["N1"], payment_method_id="credit_card_1")'
ONE_CHANGE = f'''def run() -> bool:
    user_id = tool("retail.find_user_id_by_email", email="ada@example.com")
    o = tool("retail.get_order_details", order_id="#W1")
    if o.status == "pending":
        if o.user_id == user_id:
            if any(h.payment_method_id == "credit_card_1" for h in o.payment_history):
                if any(i.item_id == "I1" and i.product_id == "P1" for i in o.items):
                    p = tool("retail.get_product_details", product_id="P1")
                    if any(v.item_id == "N1" and v.available for v in p.variants):
                        first = {CHANGE}
                        return True
    halt()
'''


def test_a_second_item_change_of_the_same_order_is_rejected(engine):
    once = parse_plan(ONE_CHANGE, plan_id="retail.once", tools=TOOL_MAP).plan
    proved, blamed = verify(engine, once, {})
    assert proved, blamed
    source = ONE_CHANGE.replace("return True", f"second = {CHANGE}\n                        return True")
    twice = parse_plan(source, plan_id="retail.twice", tools=TOOL_MAP).plan
    proved, blamed = verify(engine, twice, {})
    assert not proved
    assert "exchange_or_modify_items_once_per_order" in blamed


def test_a_write_before_a_join_is_proved_against_a_rule_over_its_item_list(engine):
    """The same change, with the return shared by every path instead of following the write.

    At the shared return the generator no longer knows the call's item list, and
    the rule needs a witness among the replaced items. The first element of the
    list is offered to the solver as a candidate; before that this
    correct plan was rejected.
    """
    source = ONE_CHANGE.replace("                        return True\n", "").replace(
        "    halt()", "    return True"
    )
    joined = parse_plan(source, plan_id="retail.joined", tools=TOOL_MAP).plan
    proved, blamed = verify(engine, joined, {})
    assert proved, blamed
    # Without the product check the joined plan is still rejected on that rule.
    unchecked = parse_plan(
        source.replace('any(v.item_id == "N1" and v.available for v in p.variants)', "p.product_id != \"\""),
        plan_id="retail.joined_unchecked",
        tools=TOOL_MAP,
    ).plan
    proved, blamed = verify(engine, unchecked, {})
    assert not proved
    assert "modify_items_same_product_available" in blamed
