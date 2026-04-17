"""Tests for Array-based list (ListArr) and dict (DictMap) encodings.

Covers:
- Tier 1: Direct Array operations (seq_len, seq_at, make_seq, seq_extract)
- Tier 2: Quantifier-based operations (seq_contains, seq_all, seq_any)
- Tier 3: UF-based operations evaluated by eval_z3 (seq_map, seq_fold_left, seq_indexof)
- Dict operations (dict_get, dict_put, has_key, to_z3/from_z3 roundtrip)
- Composition (nested operations, list concat/append)
"""

import z3
import pytest

from soteria.utils.compile import (
    list_sort, is_list_sort, list_elem_sort, list_len, list_get,
    list_append, list_concat, list_elems,
    dict_sort, is_dict_sort, dict_key_sort, dict_val_sort,
    dict_get, dict_put, has_key,
    to_z3, from_z3, eval_z3,
)
from soteria.utils.expr_parser import parse_expr, parse_expr_with_axioms


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def solver_eval(expr):
    """Use the solver to get a concrete value for an expression."""
    v = z3.FreshConst(expr.sort(), "tv")
    s = z3.Solver()
    s.add(v == expr)
    assert s.check() == z3.sat, f"unsat for {expr}"
    return s.model()[v]


LS_INT = list_sort(z3.IntSort())
LS_STR = list_sort(z3.StringSort())
DS_STR_INT = dict_sort(z3.StringSort(), z3.IntSort())


# ===========================================================================
# List sort basics
# ===========================================================================

class TestListSort:
    def test_sort_creation(self):
        assert is_list_sort(LS_INT)
        assert list_elem_sort(LS_INT) == z3.IntSort()

    def test_sort_caching(self):
        a = list_sort(z3.IntSort())
        b = list_sort(z3.IntSort())
        assert a is b

    def test_not_list_sort(self):
        assert not is_list_sort(z3.IntSort())
        assert not is_list_sort(DS_STR_INT)


# ===========================================================================
# List to_z3 / from_z3 roundtrip
# ===========================================================================

class TestListRoundtrip:
    def test_empty_list(self):
        l = to_z3([], LS_INT)
        assert from_z3(l, {}) == []

    def test_int_list(self):
        l = to_z3([10, 20, 30], LS_INT)
        assert from_z3(l, {}) == [10, 20, 30]

    def test_string_list(self):
        l = to_z3(["a", "b"], LS_STR)
        assert from_z3(l, {}) == ["a", "b"]


# ===========================================================================
# List element access
# ===========================================================================

class TestListAccess:
    def test_list_get_solver(self):
        l = to_z3([10, 20, 30], LS_INT)
        assert solver_eval(list_get(l, z3.IntVal(0))).as_long() == 10
        assert solver_eval(list_get(l, z3.IntVal(2))).as_long() == 30

    def test_list_len_solver(self):
        l = to_z3([10, 20, 30], LS_INT)
        assert solver_eval(list_len(l)).as_long() == 3

    def test_empty_list_len(self):
        l = to_z3([], LS_INT)
        assert solver_eval(list_len(l)).as_long() == 0


# ===========================================================================
# List append / concat
# ===========================================================================

class TestListMutations:
    def test_append(self):
        l = to_z3([1, 2], LS_INT)
        result = z3.simplify(list_append(l, z3.IntVal(3)))
        assert from_z3(result, {}) == [1, 2, 3]

    def test_concat(self):
        l1 = to_z3([1, 2], LS_INT)
        l2 = to_z3([3, 4], LS_INT)
        result = z3.simplify(list_concat(l1, l2))
        assert from_z3(result, {}) == [1, 2, 3, 4]


# ===========================================================================
# Dict sort basics
# ===========================================================================

class TestDictSort:
    def test_sort_creation(self):
        assert is_dict_sort(DS_STR_INT)
        assert dict_key_sort(DS_STR_INT) == z3.StringSort()
        assert dict_val_sort(DS_STR_INT) == z3.IntSort()

    def test_sort_caching(self):
        a = dict_sort(z3.StringSort(), z3.IntSort())
        b = dict_sort(z3.StringSort(), z3.IntSort())
        assert a is b

    def test_not_dict_sort(self):
        assert not is_dict_sort(z3.IntSort())
        assert not is_dict_sort(LS_INT)


# ===========================================================================
# Dict to_z3 / from_z3 roundtrip
# ===========================================================================

class TestDictRoundtrip:
    def test_empty_dict(self):
        d = to_z3({}, DS_STR_INT)
        assert from_z3(d, {}) == {}

    def test_string_int_dict(self):
        d = to_z3({"a": 1, "b": 2}, DS_STR_INT)
        assert from_z3(d, {}) == {"a": 1, "b": 2}


# ===========================================================================
# Dict operations
# ===========================================================================

class TestDictOps:
    def test_dict_get_solver(self):
        d = to_z3({"x": 10, "y": 20}, DS_STR_INT)
        assert solver_eval(dict_get(d, z3.StringVal("x"))).as_long() == 10
        assert solver_eval(dict_get(d, z3.StringVal("y"))).as_long() == 20

    def test_has_key_present(self):
        d = to_z3({"x": 10}, DS_STR_INT)
        s = z3.Solver()
        s.add(has_key(d, z3.StringVal("x")))
        assert s.check() == z3.sat

    def test_has_key_absent(self):
        d = to_z3({"x": 10}, DS_STR_INT)
        s = z3.Solver()
        s.add(z3.Not(has_key(d, z3.StringVal("z"))))
        assert s.check() == z3.sat

    def test_dict_put(self):
        d = to_z3({"a": 1}, DS_STR_INT)
        d2 = z3.simplify(dict_put(d, z3.StringVal("b"), z3.IntVal(2)))
        result = from_z3(d2, {})
        assert result == {"a": 1, "b": 2}


# ===========================================================================
# Tier 1: expr_parser — direct Array operations
# ===========================================================================

class TestExprParserTier1:
    def test_seq_len(self):
        e = parse_expr("seq_len(s)", {"s": LS_INT}, {})
        assert e.sort() == z3.IntSort()

    def test_seq_at(self):
        e = parse_expr("seq_at(s, 0)", {"s": LS_INT}, {})
        assert e.sort() == z3.IntSort()

    def test_bracket_access(self):
        e = parse_expr("s[0]", {"s": LS_INT}, {})
        assert e.sort() == z3.IntSort()

    def test_make_seq(self):
        e = parse_expr("make_seq(1, 2, 3)", {"s": LS_INT}, {})
        assert is_list_sort(e.sort())
        assert from_z3(e, {}) == [1, 2, 3]

    def test_seq_extract(self):
        e = parse_expr("seq_extract(s, 1, 2)", {"s": LS_INT}, {})
        assert is_list_sort(e.sort())

    def test_dict_bracket_access(self):
        e = parse_expr("d['x']", {"d": DS_STR_INT}, {})
        assert e.sort() == z3.IntSort()


# ===========================================================================
# Tier 2: expr_parser �� quantifier operations
# ===========================================================================

class TestExprParserTier2:
    def test_seq_contains(self):
        e = parse_expr("seq_contains(s, 1)", {"s": LS_INT}, {})
        assert e.sort() == z3.BoolSort()

    def test_seq_all(self):
        e = parse_expr("seq_all(x -> x > 0, s)", {"s": LS_INT}, {})
        assert e.sort() == z3.BoolSort()

    def test_seq_any(self):
        e = parse_expr("seq_any(x -> x == 5, s)", {"s": LS_INT}, {})
        assert e.sort() == z3.BoolSort()

    def test_seq_contains_concrete(self):
        concrete = to_z3([10, 20, 30], LS_INT)
        elems = list_elems(concrete)
        length = list_len(concrete)
        i = z3.FreshInt("ci")
        # 20 is in the list
        e = z3.Exists([i], z3.And(i >= 0, i < length, z3.Select(elems, i) == z3.IntVal(20)))
        s = z3.Solver()
        s.add(e)
        assert s.check() == z3.sat
        # 99 is not in the list
        e2 = z3.Exists([i], z3.And(i >= 0, i < length, z3.Select(elems, i) == z3.IntVal(99)))
        s2 = z3.Solver()
        s2.add(z3.Not(e2))
        assert s2.check() == z3.sat


# ===========================================================================
# seq_map: fully-defined (solver can reason about elements)
# ===========================================================================

class TestSeqMapAxiomatized:
    def test_seq_map_sort(self):
        e = parse_expr("seq_map(x -> x + 1, s)", {"s": LS_INT}, {})
        assert is_list_sort(e.sort())

    def test_seq_map_produces_axioms(self):
        """parse_expr_with_axioms returns axioms for seq_map."""
        expr, axioms = parse_expr_with_axioms("seq_map(x -> x + 1, s)", {"s": LS_INT}, {})
        assert len(axioms) >= 2, "seq_map should produce length + element axioms"

    def test_seq_map_len_preservation(self):
        """Solver can prove len preservation given axioms."""
        expr, axioms = parse_expr_with_axioms("seq_map(x -> x + 1, s)", {"s": LS_INT}, {})
        s_var = z3.Const("s", LS_INT)
        claim = list_len(expr) == list_len(s_var)
        solver = z3.Solver()
        for ax in axioms:
            solver.add(ax)
        solver.add(z3.Not(claim))
        assert solver.check() == z3.unsat, "Solver should prove len preservation with axioms"

    def test_seq_map_element_access(self):
        """Solver can prove element-wise semantics given axioms."""
        expr, axioms = parse_expr_with_axioms("seq_map(x -> x + 1, s)", {"s": LS_INT}, {})
        s_var = z3.Const("s", LS_INT)
        i = z3.Int("i")
        claim = z3.Implies(
            z3.And(i >= 0, i < list_len(s_var)),
            list_get(expr, i) == list_get(s_var, i) + 1,
        )
        solver = z3.Solver()
        for ax in axioms:
            solver.add(ax)
        solver.add(z3.Not(claim))
        assert solver.check() == z3.unsat, "Solver should prove element-wise semantics with axioms"

    def test_seq_map_concrete_eval_z3(self):
        """eval_z3 can evaluate seq_map on a concrete list via the registry."""
        concrete = to_z3([10, 20, 30], LS_INT)
        e = parse_expr("seq_map(x -> x + 1, s)", {"s": LS_INT}, {})
        substituted = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        result = eval_z3(substituted, {})
        assert result == [11, 21, 31]

    def test_seq_map_empty(self):
        concrete = to_z3([], LS_INT)
        e = parse_expr("seq_map(x -> x + 1, s)", {"s": LS_INT}, {})
        substituted = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        result = eval_z3(substituted, {})
        assert result == []

    def test_protected_map_survives_reset(self):
        """protect_map_registry preserves entries across reset_map_registry.

        Regression: before the fix, reset_map_registry wiped all entries,
        causing built-in sub-plan transitions that reference __map_N(...) at
        runtime to fail with 'multiple possible values found' inside
        solve_for_value(list_len(__map_N(concrete_list))).
        """
        from soteria.utils.z3_types import (
            _map_registry, _map_protected, reset_map_registry, protect_map_registry,
        )

        saved_protected = set(_map_protected)
        try:
            # Register a "built-in" map and protect it.
            e_builtin = parse_expr("seq_map(x -> x + 1, s)", {"s": LS_INT}, {})
            builtin_decl_name = e_builtin.decl().name()
            assert builtin_decl_name in _map_registry
            protect_map_registry()

            # Register a "transient" map (e.g. from a planner attempt).
            e_transient = parse_expr("seq_map(x -> x * 2, s)", {"s": LS_INT}, {})
            transient_decl_name = e_transient.decl().name()
            assert transient_decl_name in _map_registry
            assert transient_decl_name != builtin_decl_name

            # Reset clears only the transient entry.
            reset_map_registry()
            assert builtin_decl_name in _map_registry, "protected entry must survive"
            assert transient_decl_name not in _map_registry, "transient entry must be cleared"

            # The built-in UF still evaluates correctly on a concrete list.
            concrete = to_z3([10, 20, 30], LS_INT)
            substituted = z3.substitute(e_builtin, (z3.Const("s", LS_INT), concrete))
            assert eval_z3(substituted, {}) == [11, 21, 31]
        finally:
            _map_protected.clear()
            _map_protected.update(saved_protected)
            reset_map_registry()

    def test_seq_mapi_sort(self):
        e = parse_expr("seq_mapi(i, x -> x + i, s)", {"s": LS_INT}, {})
        assert is_list_sort(e.sort())

    def test_seq_mapi_produces_axioms(self):
        _, axioms = parse_expr_with_axioms("seq_mapi(i, x -> x + i, s)", {"s": LS_INT}, {})
        assert len(axioms) >= 2

    def test_seq_mapi_concrete_eval_z3(self):
        """eval_z3 can evaluate seq_mapi: result[i] = s[i] + i."""
        concrete = to_z3([10, 20, 30], LS_INT)
        e = parse_expr("seq_mapi(i, x -> x + i, s)", {"s": LS_INT}, {})
        substituted = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        result = eval_z3(substituted, {})
        assert result == [10, 21, 32]

    def test_seq_map_two_independent_maps(self):
        """Two seq_map calls produce independent UFs (not conflated)."""
        e1, ax1 = parse_expr_with_axioms("seq_map(x -> x + 1, s)", {"s": LS_INT}, {})
        e2, ax2 = parse_expr_with_axioms("seq_map(x -> x * 2, s)", {"s": LS_INT}, {})
        # They should be different expressions
        assert not e1.eq(e2)
        # Both should produce correct results independently
        concrete = to_z3([5, 10], LS_INT)
        s_var = z3.Const("s", LS_INT)
        r1 = eval_z3(z3.substitute(e1, (s_var, concrete)), {})
        r2 = eval_z3(z3.substitute(e2, (s_var, concrete)), {})
        assert r1 == [6, 11]
        assert r2 == [10, 20]

    def test_reset_map_registry(self):
        """reset_map_registry clears the UF registry."""
        from soteria.utils.z3_types import reset_map_registry, _map_registry
        _ = parse_expr("seq_map(x -> x + 1, s)", {"s": LS_INT}, {})
        assert len(_map_registry) > 0
        reset_map_registry()
        assert len(_map_registry) == 0


# ===========================================================================
# seq_map with custom data types and composition
# ===========================================================================

class TestSeqMapCustomTypes:
    """Non-trivial seq_map tests with Pydantic models and compositions."""

    @pytest.fixture(autouse=True)
    def setup_types(self):
        """Register Point and Segment data types for tests."""
        from pydantic import BaseModel
        from soteria.utils.compile import ToolRegistry, tool_def_from_callable

        class Point(BaseModel):
            x: int
            y: int

        class Segment(BaseModel):
            length: int
            label: str

        self.Point = Point
        self.Segment = Segment

        tr = ToolRegistry()
        # Register a dummy tool that uses these types so they get Z3 sorts
        def make_point(x: int, y: int) -> Point:
            return Point(x=x, y=y)

        def make_segment(length: int, label: str) -> Segment:
            return Segment(length=length, label=label)

        def get_points() -> list[Point]:
            return []

        tool_def_from_callable(make_point, tr)
        tool_def_from_callable(make_segment, tr)
        tool_def_from_callable(get_points, tr)

        self.tr = tr
        self.point_sort = tr.nominal_ctx["Point"]
        self.segment_sort = tr.nominal_ctx["Segment"]
        self.ls_point = list_sort(self.point_sort)
        self.custom_sorts = tr.nominal_ctx

    def test_seq_map_field_projection(self):
        """seq_map extracting a field: points -> list of x-coordinates."""
        env = {"points": self.ls_point}
        expr, axioms = parse_expr_with_axioms(
            "seq_map(p -> p.x, points)", env, self.custom_sorts,
        )
        assert is_list_sort(expr.sort())
        assert list_elem_sort(expr.sort()) == z3.IntSort()
        assert len(axioms) >= 2

    def test_seq_map_field_projection_concrete(self):
        """Concrete eval of seq_map extracting fields."""
        env = {"points": self.ls_point}
        expr = parse_expr("seq_map(p -> p.x, points)", env, self.custom_sorts)
        concrete = to_z3(
            [self.Point(x=10, y=20), self.Point(x=30, y=40)],
            self.ls_point,
        )
        substituted = z3.substitute(expr, (z3.Const("points", self.ls_point), concrete))
        result = eval_z3(substituted, self.tr.nominal_pyty_ctx)
        assert result == [10, 30]

    def test_seq_map_constructor(self):
        """seq_map building new data types from fields."""
        env = {"points": self.ls_point}
        expr, axioms = parse_expr_with_axioms(
            "seq_map(p -> Segment.make(p.x + p.y, 'seg'), points)",
            env, self.custom_sorts,
        )
        assert is_list_sort(expr.sort())
        assert list_elem_sort(expr.sort()) == self.segment_sort
        assert len(axioms) >= 2

    def test_seq_map_constructor_concrete(self):
        """Concrete eval of seq_map constructing data types."""
        env = {"points": self.ls_point}
        expr = parse_expr(
            "seq_map(p -> Segment.make(p.x + p.y, 'seg'), points)",
            env, self.custom_sorts,
        )
        concrete = to_z3(
            [self.Point(x=3, y=4), self.Point(x=10, y=20)],
            self.ls_point,
        )
        substituted = z3.substitute(expr, (z3.Const("points", self.ls_point), concrete))
        result = eval_z3(substituted, self.tr.nominal_pyty_ctx)
        assert result == [
            self.Segment(length=7, label="seg"),
            self.Segment(length=30, label="seg"),
        ]

    def test_seq_map_with_ite(self):
        """seq_map with conditional: ite(x > 0, x, 0)."""
        expr, axioms = parse_expr_with_axioms(
            "seq_map(x -> ite(x > 0, x, 0), s)", {"s": LS_INT}, {},
        )
        concrete = to_z3([-5, 3, -1, 7], LS_INT)
        substituted = z3.substitute(expr, (z3.Const("s", LS_INT), concrete))
        result = eval_z3(substituted, {})
        assert result == [0, 3, 0, 7]

    def test_seq_map_result_in_seq_all(self):
        """Solver proves: seq_all(x -> x >= 0, seq_map(x -> x * x, s))."""
        expr, axioms = parse_expr_with_axioms(
            "seq_all(y -> y >= 0, seq_map(x -> x * x, s))", {"s": LS_INT}, {},
        )
        solver = z3.Solver()
        for ax in axioms:
            solver.add(ax)
        solver.add(z3.Not(expr))
        assert solver.check() == z3.unsat, "x*x is always >= 0"

    def test_seq_map_result_in_seq_len(self):
        """Solver proves: seq_len(seq_map(f, s)) == seq_len(s) via axioms."""
        expr, axioms = parse_expr_with_axioms(
            "seq_len(seq_map(x -> x + 1, s))", {"s": LS_INT}, {},
        )
        s_var = z3.Const("s", LS_INT)
        solver = z3.Solver()
        for ax in axioms:
            solver.add(ax)
        solver.add(expr != list_len(s_var))
        assert solver.check() == z3.unsat

    def test_seq_map_result_in_seq_contains(self):
        """Solver proves: seq_contains(seq_map(x -> x * 2, s), 6) for s=[1,2,3]."""
        expr, axioms = parse_expr_with_axioms(
            "seq_contains(seq_map(x -> x * 2, s), 6)", {"s": LS_INT}, {},
        )
        concrete = to_z3([1, 2, 3], LS_INT)
        substituted = z3.substitute(expr, (z3.Const("s", LS_INT), concrete))
        sub_axioms = [z3.substitute(a, (z3.Const("s", LS_INT), concrete)) for a in axioms]
        solver = z3.Solver()
        for a in sub_axioms:
            solver.add(a)
        solver.add(z3.Not(substituted))
        assert solver.check() == z3.unsat, "6 should be in [2,4,6]"

    def test_seq_fold_over_seq_map(self):
        """Concrete: sum of squared elements via fold(map(x -> x*x, s))."""
        expr = parse_expr(
            "seq_fold_left(acc, x -> acc + x, 0, seq_map(x -> x * x, s))",
            {"s": LS_INT}, {},
        )
        concrete = to_z3([1, 2, 3], LS_INT)
        substituted = z3.substitute(expr, (z3.Const("s", LS_INT), concrete))
        result = eval_z3(substituted, {})
        assert result == 14  # 1 + 4 + 9

    def test_seq_map_preserves_element_properties(self):
        """Solver proves: if seq_all(p -> p.x > 0, points),
        then seq_all(y -> y > 0, seq_map(p -> p.x, points))."""
        env = {"points": self.ls_point}
        premise, ax1 = parse_expr_with_axioms(
            "seq_all(p -> p.x > 0, points)", env, self.custom_sorts,
        )
        conclusion, ax2 = parse_expr_with_axioms(
            "seq_all(y -> y > 0, seq_map(p -> p.x, points))",
            env, self.custom_sorts,
        )
        solver = z3.Solver()
        for ax in ax1 + ax2:
            solver.add(ax)
        solver.add(premise)
        solver.add(z3.Not(conclusion))
        assert solver.check() == z3.unsat, \
            "If all points have x>0, mapping to x should give all >0"


# ===========================================================================
# Axiomatized UFs: sorts and axiom generation
# ===========================================================================

class TestAxiomatizedUFs:
    def test_seq_fold_left_sort(self):
        e = parse_expr("seq_fold_left(acc, x -> acc + x, 0, s)", {"s": LS_INT}, {})
        assert e.sort() == z3.IntSort()

    def test_count_at_most_sort(self):
        e = parse_expr("count_at_most(x -> x > 5, s, 2)", {"s": LS_INT}, {})
        assert e.sort() == z3.BoolSort()

    def test_seq_indexof_sort(self):
        e = parse_expr("seq_indexof(s, 20, 0)", {"s": LS_INT}, {})
        assert e.sort() == z3.IntSort()

    def test_seq_indexof_axioms_returned(self):
        """parse_expr_with_axioms returns specification axioms for seq_indexof."""
        from soteria.utils.expr_parser import parse_expr_with_axioms
        expr, axioms = parse_expr_with_axioms("seq_indexof(s, 20, 0)", {"s": LS_INT}, {})
        assert len(axioms) >= 1, "seq_indexof should produce axioms"
        assert axioms[0].sort() == z3.BoolSort()

    def test_seq_indexof_axiom_satisfiable(self):
        """Axioms are satisfiable with concrete data."""
        from soteria.utils.expr_parser import parse_expr_with_axioms
        concrete = to_z3([10, 20, 30], LS_INT)
        expr, axioms = parse_expr_with_axioms("seq_indexof(s, 20, 0)", {"s": LS_INT}, {})
        s_var = z3.Const("s", LS_INT)
        solver = z3.Solver()
        for ax in axioms:
            solver.add(z3.substitute(ax, (s_var, concrete)))
        solver.add(z3.substitute(expr, (s_var, concrete)) == 1)
        assert solver.check() == z3.sat


# ===========================================================================
# eval_z3: concrete evaluation (runtime path)
# ===========================================================================

class TestEvalZ3:
    def _subst(self, expr, concrete):
        return z3.substitute(expr, (z3.Const("s", LS_INT), concrete))

    def test_seq_map(self):
        """seq_map is axiomatized; eval_z3 computes concretely via registry."""
        concrete = to_z3([10, 20, 30], LS_INT)
        e = parse_expr("seq_map(x -> x + 1, s)", {"s": LS_INT}, {})
        result = eval_z3(self._subst(e, concrete), {})
        assert result == [11, 21, 31]

    def test_seq_fold_left_sum(self):
        concrete = to_z3([10, 20, 30], LS_INT)
        e = parse_expr("seq_fold_left(acc, x -> acc + x, 0, s)", {"s": LS_INT}, {})
        result = eval_z3(self._subst(e, concrete), {})
        assert result == 60

    def test_count_at_least(self):
        """count_at_least(x -> x > 15, s, 2) should be true for [10, 20, 30]."""
        concrete = to_z3([10, 20, 30], LS_INT)
        e = parse_expr("count_at_least(x -> x > 15, s, 2)", {"s": LS_INT}, {})
        substituted = z3.substitute(e, (z3.Const("s", LS_INT), concrete))
        from soteria.utils.z3_eval import check_tauto
        assert check_tauto(substituted)

    def test_seq_indexof_found(self):
        concrete = to_z3([10, 20, 30], LS_INT)
        e = parse_expr("seq_indexof(s, 20, 0)", {"s": LS_INT}, {})
        result = eval_z3(self._subst(e, concrete), {})
        assert result == 1

    def test_seq_indexof_not_found(self):
        concrete = to_z3([10, 20, 30], LS_INT)
        e = parse_expr("seq_indexof(s, 99, 0)", {"s": LS_INT}, {})
        result = eval_z3(self._subst(e, concrete), {})
        assert result == -1

    def test_seq_fold_left_empty(self):
        concrete = to_z3([], LS_INT)
        e = parse_expr("seq_fold_left(acc, x -> acc + x, 100, s)", {"s": LS_INT}, {})
        result = eval_z3(self._subst(e, concrete), {})
        assert result == 100


# ===========================================================================
# Composition tests
# ===========================================================================

class TestComposition:
    def test_seq_len_of_make_seq(self):
        e = parse_expr("seq_len(make_seq(1, 2, 3))", {}, {})
        assert solver_eval(e).as_long() == 3

    def test_seq_at_of_make_seq(self):
        e = parse_expr("seq_at(make_seq(10, 20, 30), 1)", {}, {})
        assert solver_eval(e).as_long() == 20

    def test_list_plus_element(self):
        """Test s + elem via parse_expr (list append)."""
        e = parse_expr("s + 42", {"s": LS_INT}, {})
        assert is_list_sort(e.sort())

    def test_list_plus_list(self):
        """Test s + s via parse_expr (list concat)."""
        e = parse_expr("s + s", {"s": LS_INT}, {})
        assert is_list_sort(e.sort())

    def test_dict_of_lists(self):
        """Dict whose values are lists."""
        ds = dict_sort(z3.StringSort(), LS_INT)
        d = to_z3({"nums": [1, 2, 3], "other": [4, 5]}, ds)
        result = from_z3(d, {})
        assert result == {"nums": [1, 2, 3], "other": [4, 5]}
