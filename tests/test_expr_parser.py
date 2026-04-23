"""Unit tests for the DSL expression parser.

Covers gaps not addressed by test_list_dict_encoding.py:
  - ite (conditional expression)
  - dict builtins: has_key, dict_get_or, dict_keys_subset
  - sequence builtins: seq_head, seq_last, seq_set, seq_reverse, seq_distinct, seq_subset
  - operator precedence and unary minus
  - count predicates: count_at_most, count_at_least, count_equals
  - error handling: unknown variable, unknown function, bad syntax
"""

import z3
import pytest

from soteria.utils.expr_parser import parse_expr
from soteria.utils.exceptions import IncompleteContextError
from soteria.utils.compile import (
    list_sort, dict_sort, is_list_sort,
    to_z3, from_z3, eval_z3,
)

LS_INT = list_sort(z3.IntSort())
LS_STR = list_sort(z3.StringSort())
DS_STR_INT = dict_sort(z3.StringSort(), z3.IntSort())


def _sat(expr) -> bool:
    s = z3.Solver()
    s.add(expr)
    return s.check() == z3.sat


def _unsat(expr) -> bool:
    s = z3.Solver()
    s.add(expr)
    return s.check() == z3.unsat


# ===========================================================================
# ite — conditional expression
# ===========================================================================

class TestIte:

    def test_int_result_sort(self):
        e = parse_expr("ite(x > 0, 1, 0)", {"x": z3.IntSort()}, {})
        assert e.sort() == z3.IntSort()

    def test_true_branch_selected(self):
        e = parse_expr("ite(x > 0, 1, 0)", {"x": z3.IntSort()}, {})
        v = z3.substitute(e, (z3.Int("x"), z3.IntVal(5)))
        assert z3.simplify(v).as_long() == 1

    def test_false_branch_selected(self):
        e = parse_expr("ite(x > 0, 1, 0)", {"x": z3.IntSort()}, {})
        v = z3.substitute(e, (z3.Int("x"), z3.IntVal(-3)))
        assert z3.simplify(v).as_long() == 0

    def test_string_branches(self):
        e = parse_expr("ite(b, 'yes', 'no')", {"b": z3.BoolSort()}, {})
        assert e.sort() == z3.StringSort()

    def test_list_branches(self):
        e = parse_expr("ite(x > 0, s, make_seq(0))", {"x": z3.IntSort(), "s": LS_INT}, {})
        assert is_list_sort(e.sort())

    def test_nested_ite(self):
        e = parse_expr("ite(x > 10, 2, ite(x > 0, 1, 0))", {"x": z3.IntSort()}, {})
        x = z3.Int("x")
        assert z3.simplify(z3.substitute(e, (x, z3.IntVal(15)))).as_long() == 2
        assert z3.simplify(z3.substitute(e, (x, z3.IntVal(5)))).as_long() == 1
        assert z3.simplify(z3.substitute(e, (x, z3.IntVal(-1)))).as_long() == 0

    def test_ite_in_arithmetic(self):
        """ite result used in arithmetic."""
        e = parse_expr("ite(x > 0, 10, 5) + 1", {"x": z3.IntSort()}, {})
        x = z3.Int("x")
        assert z3.simplify(z3.substitute(e, (x, z3.IntVal(1)))).as_long() == 11
        assert z3.simplify(z3.substitute(e, (x, z3.IntVal(-1)))).as_long() == 6


# ===========================================================================
# Dict builtins
# ===========================================================================

class TestDictBuiltins:

    def test_has_key_true_sort(self):
        e = parse_expr("has_key(d, 'a')", {"d": DS_STR_INT}, {})
        assert e.sort() == z3.BoolSort()

    def test_has_key_present(self):
        d = to_z3({"a": 1, "b": 2}, DS_STR_INT)
        e = parse_expr("has_key(d, 'a')", {"d": DS_STR_INT}, {})
        v = z3.substitute(e, (z3.Const("d", DS_STR_INT), d))
        assert _sat(v)

    def test_has_key_absent(self):
        d = to_z3({"a": 1}, DS_STR_INT)
        e = parse_expr("has_key(d, 'z')", {"d": DS_STR_INT}, {})
        v = z3.substitute(e, (z3.Const("d", DS_STR_INT), d))
        assert _sat(z3.Not(v))

    def test_dict_get_or_present(self):
        d = to_z3({"x": 42}, DS_STR_INT)
        e = parse_expr("dict_get_or(d, 'x', 0)", {"d": DS_STR_INT}, {})
        v = z3.substitute(e, (z3.Const("d", DS_STR_INT), d))
        result = eval_z3(v, {})
        assert result == 42

    def test_dict_get_or_absent_returns_default(self):
        d = to_z3({}, DS_STR_INT)
        e = parse_expr("dict_get_or(d, 'missing', 99)", {"d": DS_STR_INT}, {})
        v = z3.substitute(e, (z3.Const("d", DS_STR_INT), d))
        result = eval_z3(v, {})
        assert result == 99

    def test_dict_keys_subset_true(self):
        d1 = to_z3({"a": 1}, DS_STR_INT)
        d2 = to_z3({"a": 1, "b": 2}, DS_STR_INT)
        e = parse_expr("dict_keys_subset(d1, d2)", {"d1": DS_STR_INT, "d2": DS_STR_INT}, {})
        v = z3.substitute(e,
            (z3.Const("d1", DS_STR_INT), d1),
            (z3.Const("d2", DS_STR_INT), d2),
        )
        assert _sat(v)

    def test_dict_keys_subset_false(self):
        """d1 has key 'c' which is not in d2 — not a subset."""
        d1 = to_z3({"a": 1, "c": 3}, DS_STR_INT)
        d2 = to_z3({"a": 1, "b": 2}, DS_STR_INT)
        e = parse_expr("dict_keys_subset(d1, d2)", {"d1": DS_STR_INT, "d2": DS_STR_INT}, {})
        v = z3.substitute(e,
            (z3.Const("d1", DS_STR_INT), d1),
            (z3.Const("d2", DS_STR_INT), d2),
        )
        assert _sat(z3.Not(v))


# ===========================================================================
# Sequence builtins not yet covered
# ===========================================================================

class TestSeqBuiltins:

    def test_seq_head_sort(self):
        e = parse_expr("seq_head(s)", {"s": LS_INT}, {})
        assert e.sort() == z3.IntSort()

    def test_seq_head_concrete(self):
        concrete = to_z3([10, 20, 30], LS_INT)
        e = parse_expr("seq_head(s)", {"s": LS_INT}, {})
        v = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        assert from_z3(z3.simplify(v), {}) == 10

    def test_seq_last_sort(self):
        e = parse_expr("seq_last(s)", {"s": LS_INT}, {})
        assert e.sort() == z3.IntSort()

    def test_seq_last_concrete(self):
        concrete = to_z3([10, 20, 30], LS_INT)
        e = parse_expr("seq_last(s)", {"s": LS_INT}, {})
        v = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        assert from_z3(z3.simplify(v), {}) == 30

    def test_seq_set_sort(self):
        e = parse_expr("seq_set(s, 1, 99)", {"s": LS_INT}, {})
        assert is_list_sort(e.sort())

    def test_seq_set_concrete(self):
        concrete = to_z3([10, 20, 30], LS_INT)
        e = parse_expr("seq_set(s, 1, 99)", {"s": LS_INT}, {})
        v = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        assert from_z3(z3.simplify(v), {}) == [10, 99, 30]

    def test_seq_reverse_sort(self):
        e = parse_expr("seq_reverse(s)", {"s": LS_INT}, {})
        assert is_list_sort(e.sort())

    def test_seq_reverse_concrete(self):
        concrete = to_z3([1, 2, 3], LS_INT)
        e = parse_expr("seq_reverse(s)", {"s": LS_INT}, {})
        v = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        assert from_z3(z3.simplify(v), {}) == [3, 2, 1]

    def test_seq_reverse_singleton(self):
        concrete = to_z3([7], LS_INT)
        e = parse_expr("seq_reverse(s)", {"s": LS_INT}, {})
        v = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        assert from_z3(z3.simplify(v), {}) == [7]

    def test_seq_distinct_sort(self):
        e = parse_expr("seq_distinct(s)", {"s": LS_INT}, {})
        assert e.sort() == z3.BoolSort()

    def test_seq_distinct_true(self):
        concrete = to_z3([1, 2, 3], LS_INT)
        e = parse_expr("seq_distinct(s)", {"s": LS_INT}, {})
        v = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        assert _sat(v)

    def test_seq_subset_sort(self):
        e = parse_expr("seq_subset(s1, s2)", {"s1": LS_INT, "s2": LS_INT}, {})
        assert e.sort() == z3.BoolSort()


# ===========================================================================
# Operator precedence and unary minus
# ===========================================================================

class TestOperatorPrecedence:

    def test_mul_before_add(self):
        """2 + 3 * 4 == 14, not 20."""
        e = parse_expr("2 + 3 * 4", {}, {})
        assert z3.simplify(e).as_long() == 14

    def test_add_before_mul_with_parens(self):
        """(2 + 3) * 4 == 20."""
        e = parse_expr("(2 + 3) * 4", {}, {})
        assert z3.simplify(e).as_long() == 20

    def test_unary_minus_literal(self):
        e = parse_expr("-5", {}, {})
        assert z3.simplify(e).as_long() == -5

    def test_unary_minus_variable(self):
        e = parse_expr("-x", {"x": z3.IntSort()}, {})
        v = z3.substitute(e, (z3.Int("x"), z3.IntVal(3)))
        assert z3.simplify(v).as_long() == -3

    def test_not_before_and(self):
        """NOT a AND b  ==  (NOT a) AND b."""
        e = parse_expr("NOT a AND b", {"a": z3.BoolSort(), "b": z3.BoolSort()}, {})
        a, b = z3.Bool("a"), z3.Bool("b")
        # NOT True AND True → False
        v = z3.substitute(e, (a, z3.BoolVal(True)), (b, z3.BoolVal(True)))
        assert z3.simplify(v) == z3.BoolVal(False)
        # NOT False AND True → True
        v2 = z3.substitute(e, (a, z3.BoolVal(False)), (b, z3.BoolVal(True)))
        assert z3.simplify(v2) == z3.BoolVal(True)

    def test_and_before_or(self):
        """a OR b AND c  ==  a OR (b AND c)."""
        e = parse_expr("a OR b AND c",
                       {"a": z3.BoolSort(), "b": z3.BoolSort(), "c": z3.BoolSort()}, {})
        a, b, c = z3.Bool("a"), z3.Bool("b"), z3.Bool("c")
        # False OR (True AND False) = False
        v = z3.substitute(e, (a, z3.BoolVal(False)), (b, z3.BoolVal(True)), (c, z3.BoolVal(False)))
        assert z3.simplify(v) == z3.BoolVal(False)
        # True OR (False AND False) = True
        v2 = z3.substitute(e, (a, z3.BoolVal(True)), (b, z3.BoolVal(False)), (c, z3.BoolVal(False)))
        assert z3.simplify(v2) == z3.BoolVal(True)

    def test_comparison_with_arithmetic(self):
        """a >= b + 1 is parsed as a >= (b + 1)."""
        e = parse_expr("a >= b + 1", {"a": z3.IntSort(), "b": z3.IntSort()}, {})
        assert e.sort() == z3.BoolSort()
        a, b = z3.Int("a"), z3.Int("b")
        # a=5, b=4 → 5 >= 5 → True
        v = z3.substitute(e, (a, z3.IntVal(5)), (b, z3.IntVal(4)))
        assert z3.simplify(v) == z3.BoolVal(True)
        # a=4, b=4 → 4 >= 5 → False
        v2 = z3.substitute(e, (a, z3.IntVal(4)), (b, z3.IntVal(4)))
        assert z3.simplify(v2) == z3.BoolVal(False)

    def test_double_negation(self):
        e = parse_expr("NOT NOT a", {"a": z3.BoolSort()}, {})
        a = z3.Bool("a")
        # NOT NOT True = True
        v = z3.substitute(e, (a, z3.BoolVal(True)))
        assert z3.simplify(v) == z3.BoolVal(True)


# ===========================================================================
# Count predicates
# ===========================================================================

class TestCountPredicates:

    def test_count_at_most_sort(self):
        e = parse_expr("count_at_most(x -> x > 5, s, 2)", {"s": LS_INT}, {})
        assert e.sort() == z3.BoolSort()

    def test_count_at_least_sort(self):
        e = parse_expr("count_at_least(x -> x > 5, s, 1)", {"s": LS_INT}, {})
        assert e.sort() == z3.BoolSort()

    def test_count_equals_sort(self):
        e = parse_expr("count_equals(x -> x > 5, s, 2)", {"s": LS_INT}, {})
        assert e.sort() == z3.BoolSort()

    def test_count_at_most_concrete_passes(self):
        """[1, 6, 7] has 2 elements > 5 → at_most(2) is True."""
        concrete = to_z3([1, 6, 7], LS_INT)
        e = parse_expr("count_at_most(x -> x > 5, s, 2)", {"s": LS_INT}, {})
        v = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        assert _sat(v)

    def test_count_at_most_concrete_fails(self):
        """[6, 7, 8] has 3 elements > 5 → at_most(2) is False."""
        concrete = to_z3([6, 7, 8], LS_INT)
        e = parse_expr("count_at_most(x -> x > 5, s, 2)", {"s": LS_INT}, {})
        v = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        assert _sat(z3.Not(v))

    def test_count_at_least_concrete(self):
        """[6, 1, 7] has 2 elements > 5 → at_least(1) is True."""
        concrete = to_z3([6, 1, 7], LS_INT)
        e = parse_expr("count_at_least(x -> x > 5, s, 1)", {"s": LS_INT}, {})
        v = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        assert _sat(v)

    def test_count_equals_concrete(self):
        """[6, 1, 7] has exactly 2 elements > 5 → equals(2) is True."""
        concrete = to_z3([6, 1, 7], LS_INT)
        e = parse_expr("count_equals(x -> x > 5, s, 2)", {"s": LS_INT}, {})
        v = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        assert _sat(v)

    def test_count_at_most_zero(self):
        """[1, 2, 3] has 0 elements > 5 → at_most(0) is True."""
        concrete = to_z3([1, 2, 3], LS_INT)
        e = parse_expr("count_at_most(x -> x > 5, s, 0)", {"s": LS_INT}, {})
        v = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        assert _sat(v)


# ===========================================================================
# Error handling
# ===========================================================================

class TestErrorHandling:

    def test_unknown_variable_raises(self):
        """Referencing an undeclared variable raises an error."""
        with pytest.raises(IncompleteContextError):
            parse_expr("undefined_var > 0", {}, {})

    def test_unknown_function_raises(self):
        """Calling an unknown function raises an error."""
        with pytest.raises(IncompleteContextError):
            parse_expr("nonexistent_func(1, 2)", {}, {})

    def test_unmatched_paren_raises(self):
        with pytest.raises(SyntaxError):
            parse_expr("(1 + 2", {}, {})

    def test_empty_string_raises(self):
        """An empty expression string should raise an error."""
        with pytest.raises(SyntaxError):
            parse_expr("", {}, {})


# ===========================================================================
# seq_map / seq_mapi / seq_fold_left / seq_fold_lefti
# ===========================================================================

class TestSeqHOFs:
    """Tests for higher-order list functions via parse_expr_with_axioms."""

    def test_seq_map_sort(self):
        """seq_map produces a list of the same base sort."""
        from soteria.utils.expr_parser import parse_expr_with_axioms
        ctx = {"xs": LS_INT}
        expr, _axioms = parse_expr_with_axioms("seq_map(x -> x + 1, xs)", ctx, {})
        assert is_list_sort(expr.sort())

    def test_seq_mapi_sort(self):
        """seq_mapi produces a list with index + element access."""
        from soteria.utils.expr_parser import parse_expr_with_axioms
        ctx = {"xs": LS_INT}
        expr, _axioms = parse_expr_with_axioms("seq_mapi(i, x -> x + i, xs)", ctx, {})
        assert is_list_sort(expr.sort())

    def test_seq_fold_left_sort(self):
        """seq_fold_left produces a value of the accumulator sort."""
        from soteria.utils.expr_parser import parse_expr_with_axioms
        ctx = {"xs": LS_INT}
        expr, _axioms = parse_expr_with_axioms("seq_fold_left(acc, x -> acc + x, 0, xs)", ctx, {})
        assert expr.sort() == z3.IntSort()

    def test_seq_fold_lefti_sort(self):
        """seq_fold_lefti includes an index binder."""
        from soteria.utils.expr_parser import parse_expr_with_axioms
        ctx = {"xs": LS_INT}
        expr, _axioms = parse_expr_with_axioms(
            "seq_fold_lefti(i, acc, x -> acc + x * i, 0, xs)", ctx, {}
        )
        assert expr.sort() == z3.IntSort()


# ===========================================================================
# Verifier timeout detection
# ===========================================================================

class TestVerifierTimeout:
    """Test that the verifier correctly distinguishes timeout from failure."""

    def test_timeout_prefix_in_message(self):
        """SolverTimeoutError raised during spec.check() produces TIMEOUT: prefix."""
        from soteria.verify.verifier import Verifier
        from soteria.verify.language.core import Spec
        from soteria.verify.language.pgraph import SolverTimeoutError
        from unittest.mock import MagicMock

        class TimeoutSpec(Spec):
            def check(self, pgraph, env, proof_cache):
                raise SolverTimeoutError("test timeout")

            def describe(self):
                return "timeout spec"

            def raw_formula(self):
                return "timeout"

            def fix(self):
                return "fix timeout"

        # Mock the plan and pgraph to avoid complex setup
        mock_plan = MagicMock()
        v = Verifier.__new__(Verifier)
        v.specs = []
        v.plan = mock_plan
        v.backend = "z3"
        v.pgraph = MagicMock()
        v.pgraph.reset_solver = MagicMock()
        v.proof_cache = {}

        ok, msg, fix = v.check(TimeoutSpec())

        assert not ok
        assert msg.startswith("TIMEOUT:")
        assert "fix timeout" in fix


# ===========================================================================
# Optional coercion: None → Optional_T.none(), val → Optional_T.some(val)
# ===========================================================================

class TestOptionalCoercion:
    """End-to-end: Python None/value in guards compiles to Optional constructors."""

    @pytest.fixture(scope="class")
    def opt_env(self):
        """Registry with a tool returning a type that has an Optional field."""
        from soteria.utils.compile import ToolRegistry, tool_def_from_callable
        from dataclasses import dataclass
        from typing import Optional

        @dataclass
        class Item:
            name: str
            tag: Optional[str] = None

        def get_item(item_id: str) -> Item:
            return Item(name="", tag=None)

        tr = ToolRegistry()
        tool_def_from_callable(get_item, tr, pre="item_id != ''")
        return tr

    def _get_item_and_opt_sort(self, opt_env):
        """Return (Item z3 sort, Optional_str sort) from the registry."""
        item_sort = opt_env.nominal_ctx["Item"]
        tag_acc = item_sort.accessor(0, 1)
        return item_sort, tag_acc.range()

    def test_none_comparison_compiles(self, opt_env):
        """``item.tag == None`` compiles to is_none(item.tag)."""
        from soteria.plan import Plan
        from soteria.utils.compile import PlanRegistry

        plan_text = '''
def main():
    item_id: str = 'x'

    @state
    def lookup():
        item = call(get_item, item_id)
        goto(check)

    @state
    def check():
        if item.tag == None:
            goto(done)
        else:
            goto(done)

    accepting(done)
'''
        pr = PlanRegistry()
        plans = Plan.parse_from(plan_text, opt_env, pr)
        plan = plans["main"]
        guards = [t.guard for t in plan.transitions if t.src == "check"]
        assert len(guards) >= 2
        none_guard = guards[0]

        # Build the expected expression: is_none(item.tag)
        item_sort, opt_sort = self._get_item_and_opt_sort(opt_env)
        item_const = z3.Const("item", item_sort)
        tag_acc = item_sort.accessor(0, 1)
        expected = opt_sort.recognizer(0)(tag_acc(item_const))

        s = z3.Solver()
        s.add(none_guard != expected)
        assert s.check() == z3.unsat, (
            f"Guard {none_guard} is not equivalent to is_none(item.tag)"
        )

    def test_value_comparison_compiles(self, opt_env):
        """``item.tag == 'hello'`` compiles to is_some(item.tag) AND value(item.tag) == 'hello'."""
        from soteria.plan import Plan
        from soteria.utils.compile import PlanRegistry

        plan_text = '''
def main():
    item_id: str = 'x'

    @state
    def lookup():
        item = call(get_item, item_id)
        goto(check)

    @state
    def check():
        if item.tag == 'hello':
            goto(done)
        else:
            goto(done)

    accepting(done)
'''
        pr = PlanRegistry()
        plans = Plan.parse_from(plan_text, opt_env, pr)
        plan = plans["main"]
        guards = [t.guard for t in plan.transitions if t.src == "check"]
        assert len(guards) >= 2
        value_guard = guards[0]

        # Build expected: And(is_some(item.tag), value(item.tag) == "hello")
        item_sort, opt_sort = self._get_item_and_opt_sort(opt_env)
        item_const = z3.Const("item", item_sort)
        tag_acc = item_sort.accessor(0, 1)
        tag_expr = tag_acc(item_const)
        expected = z3.And(
            opt_sort.recognizer(1)(tag_expr),
            opt_sort.accessor(1, 0)(tag_expr) == z3.StringVal("hello"),
        )

        s = z3.Solver()
        s.add(value_guard != expected)
        assert s.check() == z3.unsat, (
            f"Guard {value_guard} is not equivalent to "
            f"And(is_some(item.tag), value(item.tag) == 'hello')"
        )


# ===========================================================================
# Parser warning for missing accepting()
# ===========================================================================

class TestParserWarnings:
    """Tests for parser diagnostic warnings."""

    def test_no_accepting_warns(self):
        from soteria.utils.py_parser import parse_plans_py
        source = '''
def p():
    @state
    def s():
        goto(t)

    halting(t)
'''
        with pytest.warns(UserWarning, match="no accepting"):
            parse_plans_py(source)
