import os
import shutil
import subprocess

import pytest

from soteria.language.expressions import (
    Field,
    Quantifier,
    Record,
    evaluate,
    infer_type,
    literal,
)
from soteria.language.expressions import (
    Operation as Op,
)
from soteria.language.expressions import (
    Operator as O,
)
from soteria.language.expressions import (
    QuantifierKind as Q,
)
from soteria.language.expressions import (
    Variable as V,
)
from soteria.language.types import Primitive as P
from soteria.language.types import RecordType, SequenceType
from soteria.verification.dafny.expressions import ExpressionEncoder, TranslationError


def test_typed_symbols_and_string_escaping():
    encoder = ExpressionEncoder()
    typ = RecordType((("x); assert false;", P.INT), ("é", SequenceType(P.STRING))))
    encoded = encoder.encode(
        Field(V("input"), "x); assert false;"), {"input": typ}, {"input": "p0"}
    )
    assert encoded.text == "(p0).f0"
    assert "assert" not in encoder.declarations
    assert encoder.value('"\\\n☃😀', P.STRING) == '"\\"\\\\\\U{A}\\U{2603}\\U{1F600}"'
    with pytest.raises(TranslationError, match="surrogates"):
        encoder.value("\ud800", P.STRING)


def test_missing_symbols_and_invalid_types_fail_explicitly():
    encoder = ExpressionEncoder()
    with pytest.raises(TranslationError):
        encoder.encode(V("x"), {"x": P.INT}, {})
    with pytest.raises(TranslationError):
        encoder.encode(Op(O.ADD, (literal(True), literal(1))), {}, {})


def _verify(tmp_path, source):
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY to run backend integration tests")
    path = tmp_path / "expressions.dfy"
    path.write_text(source)
    return subprocess.run(
        [executable, "verify", str(path), "--cores", "1", "--verification-time-limit", "10"],
        capture_output=True,
        text=True,
        timeout=45,
    )


def test_concrete_results_agree_with_real_dafny(tmp_path):
    sequence = literal((2, 3), SequenceType(P.INT))
    exprs = [
        literal(None),
        literal('"\\\n☃😀'),
        Op(O.AT, (sequence, literal(1))),
        Op(O.LENGTH, (sequence,)),
        Quantifier(Q.ALL, "x", sequence, Op(O.GT, (V("x"), literal(0)))),
        Quantifier(Q.ANY, "x", sequence, Op(O.EQ, (V("x"), literal(3)))),
        Quantifier(Q.ANY, "x", literal((), SequenceType(P.INT)), literal(True)),
        Op(
            O.EQ, (literal((), SequenceType(RecordType())), literal((), SequenceType(RecordType())))
        ),
    ]
    for operator in (O.ADD, O.SUB, O.MUL, O.EQ, O.NE, O.LT, O.LE, O.GT, O.GE):
        exprs.append(Op(operator, (literal(-7), literal(3))))
    for operator in (O.AND, O.OR):
        exprs.append(Op(operator, (literal(False), literal(True))))
    exprs.append(Op(O.NOT, (literal(False),)))
    exprs.append(Record((("computed", Op(O.ADD, (literal(2), literal(3)))), ("empty", Record()))))
    exprs.append(Op(O.CONCAT, (Op(O.SINGLETON, (literal(7),)), Op(O.SINGLETON, (literal(7),)))))
    encoder = ExpressionEncoder()
    assertions = []
    for expr in exprs:
        actual = evaluate(expr, {}, {})
        assert actual.known
        translated = encoder.encode(expr, {}, {})
        expected = encoder.value(actual.value, infer_type(expr, {}))
        assertions.extend(
            [f"assert {translated.defined};", f"assert ({translated.text}) == ({expected});"]
        )
    result = _verify(
        tmp_path, encoder.declarations + "\nghost method Test() {\n" + "\n".join(assertions) + "\n}"
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_strict_errors_cannot_hide_behind_false_or_existential_witness(tmp_path):
    empty = literal((), SequenceType(P.INT))
    bad = Op(O.EQ, (Op(O.AT, (empty, literal(0))), literal(1)))
    encoder = ExpressionEncoder()
    exprs = [
        Op(O.AND, (literal(False), bad)),
        Quantifier(
            Q.ANY,
            "x",
            literal((0, 1), SequenceType(P.INT)),
            Op(O.OR, (Op(O.EQ, (V("x"), literal(0))), bad)),
        ),
    ]
    for expr in exprs:
        assert evaluate(expr, {}, {}).error
    methods = "\n".join(
        f"ghost method Error{i}() {{ assert {encoder.encode(expr, {}, {}).defined}; }}"
        for i, expr in enumerate(exprs)
    )
    result = _verify(tmp_path, encoder.declarations + "\n" + methods)
    assert result.returncode == 4, result.stdout + result.stderr
    assert "0 verified, 2 errors" in result.stdout


def test_unknown_quantifier_source_does_not_evaluate_its_predicate(tmp_path):
    typ = SequenceType(SequenceType(P.INT))
    predicate = Op(O.EQ, (Op(O.AT, (V("item"), literal(0))), literal(1)))
    expression = Op(O.OR, (Quantifier(Q.ANY, "item", V("items"), predicate), literal(True)))
    assert evaluate(expression, {}, {"items": typ}).is_true
    encoder = ExpressionEncoder()
    encoded = encoder.encode(
        expression, {"items": typ}, {"items": "items"}, availability={"items": "false"}
    )
    # The unusable symbolic placeholder deliberately contains an empty inner
    # sequence. Concrete evaluation never enters its quantifier body.
    initialization = f"var items := {encoder.value(((),), typ)};"
    source = (
        encoder.declarations
        + "\nghost method Check() {\n"
        + initialization
        + f"\nassert {encoded.defined};\nassert {encoded.available};\nassert {encoded.text};\n}}"
    )
    result = _verify(tmp_path, source)
    assert result.returncode == 0, result.stdout + result.stderr
