"""Quantifiers over sequences of unknown length name the terms a proof needs (design D22).

Dafny's solver uses a quantified fact only at terms it already has, and it does not
look for terms inside a nested quantifier. Each test states a fact as a hypothesis
and asks for a consequence that needs one instance of it.
"""

import os
import shutil

import pytest

from soteria.authoring import parse_expression
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.verification.dafny.expressions import ExpressionEncoder
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import Obligation, VerificationProgram

ITEM = RecordType((("id", Primitive.STRING), ("ok", Primitive.BOOL)))
SCHEMA = {"ids": SequenceType(Primitive.STRING), "items": SequenceType(ITEM)}
NAMES = {"ids": "ids", "items": "items"}
EVERY_ID_IS_AN_ITEM = "all(any(i.id == x for i in items) for x in ids)"


def encode(encoder, text):
    encoded = encoder.encode(parse_expression(text, SCHEMA), SCHEMA, NAMES)
    assert encoded.defined == "true" and encoded.available == "true"
    return encoded.text


def proves(hypotheses, goal):
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    encoder = ExpressionEncoder()
    guards = [encode(encoder, text) for text in hypotheses]
    claim = encode(encoder, goal)
    body = f"assert {claim};"
    for guard in reversed(guards):
        body = f"if ({guard}) {{ {body} }}"
    parameters = f"ids: seq<string>, items: {encoder.type_name(SequenceType(ITEM))}"
    source = f"ghost method VerifyPlan({parameters}) {{\n{body}\n}}\n"
    program = VerificationProgram(
        encoder.declarations_for(source) + "\n" + source,
        (Obligation("claim", "policy", "terms"),),
        (),
        {},
    )
    return DafnyRunner(executable).verify(program).proved


def test_an_element_hidden_under_a_nested_quantifier_is_named_in_the_range():
    encoder = ExpressionEncoder()
    text = encode(encoder, EVERY_ID_IS_AN_ITEM)
    assert "(0 <= q0 < |ids|) && Term((ids)[q0]) ==>" in text
    # The inner body shows its element; no term is added there.
    assert "Term((items)[q1])" not in text
    assert "predicate Term<T>(x: T) { true }" in encoder.declarations_for(text)


def test_a_flat_universal_is_written_as_before():
    encoder = ExpressionEncoder()
    text = encode(encoder, "all(i.ok for i in items)")
    assert text == "(forall q0: int {:trigger (items)[q0]} :: (0 <= q0 < |items|) ==> (((items)[q0]).f1))"
    assert "Term" not in encoder.declarations_for(text)


def test_an_existential_offers_its_first_element():
    encoder = ExpressionEncoder()
    text = encode(encoder, "any(i.ok for i in items)")
    assert text.startswith("(((|items| > 0) ==> Term((items)[0])) ==> (exists q0: int")


def test_a_for_all_exists_fact_proves_itself():
    assert proves([EVERY_ID_IS_AN_ITEM], EVERY_ID_IS_AN_ITEM)


def test_an_exists_for_all_fact_proves_itself():
    fact = "any(all(i.id != x for i in items) for x in ids)"
    assert proves([fact], fact)


def test_all_elements_of_a_nonempty_list_give_some_element():
    assert proves(["len(items) >= 1", "all(i.ok for i in items)"], "any(i.ok for i in items)")


def test_one_listed_id_is_an_item_when_every_listed_id_is():
    assert proves(
        ["len(ids) >= 1", EVERY_ID_IS_AN_ITEM], "any(any(i.id == x for i in items) for x in ids)"
    )


def test_the_terms_prove_nothing_false():
    assert not proves([], "any(i.ok for i in items)")
    assert not proves(["len(items) >= 1"], "any(i.ok for i in items)")
    assert not proves([EVERY_ID_IS_AN_ITEM], "all(i.ok for i in items)")
    assert not proves(["all(i.ok for i in items)"], "any(i.ok for i in items)")
