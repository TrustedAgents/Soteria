import os
import shutil

import pytest

from soteria.language.expressions import Operation, Operator, Quantifier, QuantifierKind, Variable
from soteria.language.types import Primitive, SequenceType
from soteria.verification.dafny.expressions import ExpressionEncoder
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import Obligation, ProofStatus, VerificationProgram


@pytest.mark.parametrize("length,proved", [(2, True), (1, False), (0, False)])
def test_finite_nested_quantifiers_prove_witnesses_and_validate_their_expansion_length(
    length, proved
):
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    source = Variable("values")
    formula = Quantifier(
        QuantifierKind.ALL,
        "x",
        source,
        Quantifier(
            QuantifierKind.ANY, "y", source, Operation(Operator.EQ, (Variable("x"), Variable("y")))
        ),
    )
    encoder = ExpressionEncoder()
    encoded = encoder.encode(
        formula,
        {"values": SequenceType(Primitive.INT)},
        {"values": "xs"},
        sequence_lengths={source: length},
    )
    program = VerificationProgram(
        encoder.declarations
        + "\nghost method VerifyPlan() {\n"
        + "var xs: seq<int> := [1, 2];\n"
        + f"assert {encoded.defined};\nassert {encoded.text};\n}}\n",
        (Obligation("formula", "policy", "nested"),),
        (),
        {},
    )
    report = DafnyRunner(executable).verify(program)
    assert report.proved is proved, report.diagnostics
    if not proved:
        assert report.results[0].status == ProofStatus.UNKNOWN
