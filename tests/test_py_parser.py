"""Unit tests for the Python AST-based plan parser.

Tests parse_plans_py() and the PlanDef it produces — mirrors
test_dsl_parser.py structure for parity.
"""

import ast
import pytest

from soteria.utils.py_parser import parse_plans_py, _ast_to_dsl, normalize_expr_string


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def one_plan(text: str):
    """Parse text containing exactly one plan and return its PlanDef."""
    plans = parse_plans_py(text)
    assert len(plans) == 1, f"Expected 1 plan, got {list(plans)}"
    return list(plans.values())[0]


# ===========================================================================
# _ast_to_dsl expression conversion
# ===========================================================================

class TestAstToDsl:
    """Test the Python AST → DSL string conversion."""

    def _convert(self, expr_str: str) -> str:
        """Parse a Python expression and convert to DSL string."""
        tree = ast.parse(expr_str, mode="eval")
        return _ast_to_dsl(tree.body, expr_str)

    def test_integer(self):
        assert self._convert("42") == "42"

    def test_negative_integer(self):
        assert self._convert("-1") == "-1"

    def test_float(self):
        assert self._convert("3.14") == "3.14"

    def test_string(self):
        assert self._convert("'hello'") == "'hello'"

    def test_true(self):
        assert self._convert("True") == "true"

    def test_false(self):
        assert self._convert("False") == "false"

    def test_variable(self):
        assert self._convert("x") == "x"

    def test_attribute(self):
        assert self._convert("x.field") == "x.field"

    def test_nested_attribute(self):
        assert self._convert("x.a.b") == "x.a.b"

    def test_subscript_int(self):
        assert self._convert("x[0]") == "x[0]"

    def test_subscript_string(self):
        assert self._convert("x['key']") == "x['key']"

    def test_subscript_neg_one(self):
        assert self._convert("s[-1]") == "seq_last(s)"

    def test_subscript_neg_two(self):
        assert self._convert("s[-2]") == "s[seq_len(s) - 2]"

    def test_subscript_neg_three(self):
        assert self._convert("items[-3]") == "items[seq_len(items) - 3]"

    def test_arithmetic_add(self):
        assert self._convert("x + 1") == "x + 1"

    def test_arithmetic_sub(self):
        assert self._convert("x - y") == "x - y"

    def test_arithmetic_mul(self):
        assert self._convert("x * 2") == "x * 2"

    def test_arithmetic_div(self):
        assert self._convert("x / y") == "x / y"

    def test_arithmetic_mod(self):
        assert self._convert("x % 3") == "x % 3"

    def test_comparison_gt(self):
        assert self._convert("x > 0") == "x > 0"

    def test_comparison_eq(self):
        assert self._convert("x == 'hello'") == "x == 'hello'"

    def test_comparison_neq(self):
        assert self._convert("x != y") == "x != y"

    def test_bool_and(self):
        assert self._convert("x > 0 and y < 10") == "x > 0 AND y < 10"

    def test_bool_or(self):
        assert self._convert("x > 0 or y > 0") == "x > 0 OR y > 0"

    def test_bool_not(self):
        assert self._convert("not x") == "NOT x"

    def test_len_to_seq_len(self):
        assert self._convert("len(flights)") == "seq_len(flights)"

    def test_len_nested(self):
        assert self._convert("len(r.flights)") == "seq_len(r.flights)"

    def test_in_to_seq_contains(self):
        result = self._convert("e in s")
        assert result == "seq_contains(s, e)"

    def test_not_in(self):
        result = self._convert("e not in s")
        assert result == "NOT seq_contains(s, e)"

    def test_list_literal(self):
        assert self._convert("[1, 2, 3]") == "make_seq(1, 2, 3)"

    def test_empty_list(self):
        assert self._convert("[]") == "make_seq()"

    def test_ternary(self):
        result = self._convert("'yes' if x > 0 else 'no'")
        assert result == "ite(x > 0, 'yes', 'no')"

    def test_list_comprehension(self):
        result = self._convert("[f.price for f in flights]")
        assert result == "seq_map(f -> f.price, flights)"

    def test_all_generator(self):
        result = self._convert("all(x > 0 for x in items)")
        assert result == "seq_all(x -> x > 0, items)"

    def test_any_generator(self):
        result = self._convert("any(s == 'cancelled' for s in statuses)")
        assert result == "seq_any(s -> s == 'cancelled', statuses)"

    def test_dict_get(self):
        result = self._convert("d.get('key', 0)")
        assert result == "dict_get_or(d, 'key', 0)"

    def test_fold_lambda(self):
        result = self._convert("fold(lambda acc, x: acc + x, 0, items)")
        assert result == "seq_fold_left(acc, x -> acc + x, 0, items)"

    def test_at_most_lambda(self):
        result = self._convert("at_most(lambda x: x > 0, items, 3)")
        assert result == "count_at_most(x -> x > 0, items, 3)"

    def test_at_least_lambda(self):
        result = self._convert("at_least(lambda x: x > 0, items, 2)")
        assert result == "count_at_least(x -> x > 0, items, 2)"

    def test_exactly_lambda(self):
        result = self._convert("exactly(lambda x: x == 0, items, 1)")
        assert result == "count_equals(x -> x == 0, items, 1)"

    def test_dsl_passthrough_seq_len(self):
        """DSL-native calls pass through unchanged."""
        assert self._convert("seq_len(x)") == "seq_len(x)"

    def test_dsl_passthrough_has_key(self):
        assert self._convert("has_key(d, 'k')") == "has_key(d, 'k')"

    def test_dsl_passthrough_ite(self):
        assert self._convert("ite(c, a, b)") == "ite(c, a, b)"

    def test_dsl_passthrough_make_seq(self):
        assert self._convert("make_seq(1, 2, 3)") == "make_seq(1, 2, 3)"

    def test_dsl_passthrough_seq_map(self):
        """seq_map with -> syntax can't be parsed as Python; test passthrough of call form."""
        assert self._convert("seq_contains(s, e)") == "seq_contains(s, e)"

    def test_custom_type_constructor(self):
        assert self._convert("Type.ctor(a, b)") == "Type.ctor(a, b)"

    def test_custom_type_recognizer(self):
        assert self._convert("Type.is_ctor(v)") == "Type.is_ctor(v)"

    def test_chained_comparison(self):
        """Python chained comparison x < y < z → x < y AND y < z."""
        result = self._convert("0 < x < 10")
        assert "AND" in result
        assert "0 < x" in result
        assert "x < 10" in result

    # ----- Explicit rejections for unsupported Python constructs -----

    def test_none_literal_rejected(self):
        with pytest.raises(ValueError, match="None is not supported"):
            self._convert("x == None")

    def test_set_literal_rejected(self):
        with pytest.raises(ValueError, match="[Ss]et literals"):
            self._convert("x in {1, 2, 3}")

    def test_dict_literal_rejected(self):
        with pytest.raises(ValueError, match="[Dd]ict literals"):
            self._convert("{'a': 1}")

    def test_fstring_rejected(self):
        with pytest.raises(ValueError, match="f-strings"):
            self._convert("f'hello {name}'")

    def test_walrus_rejected(self):
        with pytest.raises(ValueError, match="walrus"):
            self._convert("(y := x + 1) > 0")

    def test_slice_rejected(self):
        with pytest.raises(ValueError, match="[Ss]lice"):
            self._convert("s[1:3]")

    def test_filtered_comprehension_rejected(self):
        with pytest.raises(ValueError, match="[Ff]iltered"):
            self._convert("[x for x in s if x > 0]")

    def test_kwargs_in_expression_rejected(self):
        with pytest.raises(ValueError, match="[Kk]eyword arguments"):
            self._convert("foo(x=1)")

    def test_set_comprehension_rejected(self):
        with pytest.raises(ValueError, match="comprehension"):
            self._convert("{x for x in s}")

    def test_starred_rejected(self):
        with pytest.raises(ValueError, match="[Ss]tarred|unpack"):
            self._convert("foo(*xs)")


# ===========================================================================
# Basic structure
# ===========================================================================

class TestBasicStructure:

    def test_plan_name_is_dict_key(self):
        plans = parse_plans_py("""
def my_plan():
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert "my_plan" in plans

    def test_initial_state_is_first_state(self):
        pdef = one_plan("""
def p():
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert pdef.initial_state == "start"

    def test_accepting_recorded(self):
        pdef = one_plan("""
def p():
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert "done" in pdef.accepting

    def test_halting_recorded(self):
        pdef = one_plan("""
def p():
    @state
    def start():
        goto(err)
    halting(err)
""")
        assert "err" in pdef.halting

    def test_multiple_accepting_halting(self):
        pdef = one_plan("""
def p():
    x: int = 0
    @state
    def start():
        if x > 0:
            goto(pos)
        elif x < 0:
            goto(neg)
        else:
            goto(zero)
    accepting(pos)
    accepting(zero)
    halting(neg)
""")
        assert "pos" in pdef.accepting
        assert "zero" in pdef.accepting
        assert "neg" in pdef.halting

    def test_states_list(self):
        pdef = one_plan("""
def p():
    @state
    def start():
        goto(mid)
    @state
    def mid():
        goto(done)
    accepting(done)
""")
        assert "start" in pdef.states
        assert "mid" in pdef.states

    def test_empty_string_returns_empty(self):
        assert parse_plans_py("") == {}
        assert parse_plans_py("   \n  ") == {}


# ===========================================================================
# Input / variable declarations
# ===========================================================================

class TestVariableDeclarations:

    def test_int_input(self):
        pdef = one_plan("""
def p():
    count: int = 5
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert pdef.variables["count"] == "int"
        assert pdef.initial_ctx["count"] == "5"

    def test_string_input(self):
        pdef = one_plan("""
def p():
    name: str = 'alice'
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert pdef.variables["name"] == "str"
        assert pdef.initial_ctx["name"] == "'alice'"

    def test_bool_input(self):
        pdef = one_plan("""
def p():
    flag: bool = True
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert pdef.variables["flag"] == "bool"
        assert pdef.initial_ctx["flag"] == "true"

    def test_list_input_type(self):
        pdef = one_plan("""
def p():
    ids: list[str] = []
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert "ids" in pdef.variables
        assert pdef.variables["ids"] == "list[str]"

    def test_input_names_recorded(self):
        pdef = one_plan("""
def p():
    user_id: str = 'u1'
    count: int = 3
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert "user_id" in pdef.input_names
        assert "count" in pdef.input_names

    def test_subplan_params_as_inputs(self):
        pdef = one_plan("""
def sub(reservation_id: str, amount: int):
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert "reservation_id" in pdef.variables
        assert pdef.variables["reservation_id"] == "str"
        assert "amount" in pdef.variables
        assert pdef.variables["amount"] == "int"
        assert "reservation_id" in pdef.input_names
        # Sub-plan params have no initial_ctx
        assert "reservation_id" not in pdef.initial_ctx

    def test_outputs_block(self):
        pdef = one_plan("""
def p(x: int) -> Outputs(result=int):
    @state
    def start():
        result = x
        goto(done)
    accepting(done)
""")
        assert "result" in pdef.outputs
        assert pdef.outputs["result"] == "int"
        # outputs are also plan variables
        assert "result" in pdef.variables

    def test_requires_parsed(self):
        pdef = one_plan("""
def p():
    x: int = 5
    requires(x > 0)
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert len(pdef.requires) == 1
        assert "x > 0" in pdef.requires[0]

    def test_ensures_parsed(self):
        pdef = one_plan("""
def p(x: int) -> Outputs(result=int):
    ensures(result >= x)
    @state
    def start():
        result = x
        goto(done)
    accepting(done)
""")
        assert len(pdef.ensures) == 1
        assert "result >= x" in pdef.ensures[0]

    def test_uses_parsed(self):
        pdef = one_plan("""
def p():
    uses(helper)
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert "helper" in pdef.uses

    def test_uses_multiple(self):
        pdef = one_plan("""
def p():
    uses(helper1, helper2)
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert "helper1" in pdef.uses
        assert "helper2" in pdef.uses


# ===========================================================================
# Transitions
# ===========================================================================

class TestTransitions:

    def test_unconditional_call(self):
        pdef = one_plan("""
def p():
    id: str = 'x'
    @state
    def start():
        v = call(fetch, id)
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        assert t.action == "fetch"
        assert t.src == "start"
        assert t.dst == "done"
        assert t.guard is None
        assert t.update.get("v") == "$__result__"

    def test_bare_call_no_result(self):
        pdef = one_plan("""
def p():
    @state
    def start():
        call(notify, 'hello')
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        assert t.action == "notify"
        assert "$__result__" not in t.update.values()

    def test_guarded_transition(self):
        pdef = one_plan("""
def p():
    x: int = 5
    @state
    def start():
        if x > 0:
            goto(yes)
        else:
            goto(no)
    accepting(yes)
    halting(no)
""")
        guarded = [t for t in pdef.transitions if t.dst == "yes"]
        assert len(guarded) == 1
        assert guarded[0].guard is not None
        assert "x > 0" in guarded[0].guard

    def test_otherwise_transition(self):
        pdef = one_plan("""
def p():
    x: int = 0
    @state
    def start():
        if x > 10:
            goto(hi)
        else:
            goto(lo)
    accepting(hi)
    accepting(lo)
""")
        otherwise = [t for t in pdef.transitions if t.dst == "lo"]
        assert len(otherwise) == 1
        assert otherwise[0].guard == "otherwise"

    def test_multiple_guards_from_same_state(self):
        pdef = one_plan("""
def p():
    x: int = 0
    @state
    def start():
        if x > 10:
            goto(hi)
        elif x > 5:
            goto(mid)
        else:
            goto(lo)
    accepting(hi)
    accepting(mid)
    halting(lo)
""")
        from_start = [t for t in pdef.transitions if t.src == "start"]
        assert len(from_start) == 3

    def test_update_with_expression(self):
        pdef = one_plan("""
def p():
    x: int = 3
    @state
    def start():
        y = x + 1
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        assert "y" in t.update
        assert "x + 1" in t.update["y"]

    def test_call_with_literal_args(self):
        pdef = one_plan("""
def p():
    @state
    def start():
        result = call(fetch, 'hardcoded')
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        assert t.action == "fetch"
        assert len(t.args) == 1

    def test_call_with_kwargs_raises(self):
        """call() does not accept keyword arguments (would silently drop them before)."""
        with pytest.raises(ValueError, match="call.*keyword arguments"):
            one_plan("""
def p():
    amount: int = 50
    @state
    def start():
        result = call(charge, amount=amount)
        goto(done)
    accepting(done)
""")

    def test_invoke_with_kwargs_raises(self):
        with pytest.raises(ValueError, match="invoke.*keyword arguments"):
            one_plan("""
def p():
    rid: str = 'r1'
    uses(sub)
    @state
    def start():
        result = invoke(sub, reservation_id=rid)
        goto(done)
    accepting(done)
""")

    def test_noop_transition(self):
        pdef = one_plan("""
def p():
    x: int = 5
    @state
    def start():
        if x > 0:
            goto(done)
        else:
            goto(err)
    accepting(done)
    halting(err)
""")
        t = [t for t in pdef.transitions if t.dst == "done"][0]
        assert t.action == "noop"

    def test_alias_shadowing_raises(self):
        """Rebinding the call result alias in the same branch is rejected."""
        with pytest.raises(ValueError, match="shadow"):
            one_plan("""
def p():
    id: str = 'x'
    @state
    def start():
        v = call(fetch, id)
        v = 5
        goto(done)
    accepting(done)
""")

    def test_result_alias_rewriting(self):
        """var = call(tool, args) followed by field access rewrites alias to $__result__."""
        pdef = one_plan("""
def p():
    id: str = 'x'
    @state
    def start():
        res = call(get_reservation, id)
        x = res.field1
        y = res.field2
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        assert t.update["res"] == "$__result__"
        assert t.update["x"] == "$__result__.field1"
        assert t.update["y"] == "$__result__.field2"

    def test_alias_not_rewritten_inside_string_literal(self):
        """Alias name appearing inside a string literal must NOT be rewritten.

        A naive regex-based rewriter would corrupt the string.
        """
        pdef = one_plan("""
def p():
    id: str = 'x'
    @state
    def start():
        res = call(get_reservation, id)
        msg = 'hello res world'
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        # The string literal must be preserved verbatim
        assert t.update["msg"] == "'hello res world'"
        # The result capture is still rewritten
        assert t.update["res"] == "$__result__"

    def test_string_literal_with_apostrophe(self):
        """String values containing apostrophes must be correctly escaped."""
        pdef = one_plan("""
def p():
    @state
    def start():
        msg = "can't stop"
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        # The emitted DSL string must be a valid literal (double-quoted to
        # preserve the apostrophe).
        emitted = t.update["msg"]
        # Either form is valid; what matters is that the apostrophe isn't
        # breaking the literal.
        assert emitted in ('"can\'t stop"', "'can\\'t stop'")

    def test_alias_not_rewritten_as_attribute_name(self):
        """When alias matches an attribute name (e.g., x.res), the attr stays.

        Only bare Name references to the alias are the result; attribute
        names like ``x.res`` are a field access on ``x``, not a reference to
        the captured result.
        """
        pdef = one_plan("""
def p():
    id: str = 'x'
    @state
    def start():
        res = call(get_reservation, id)
        other = res.inner.res
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        # First `res` (the Name) → $__result__; trailing .res (attr) unchanged
        assert t.update["other"] == "$__result__.inner.res"


# ===========================================================================
# llm_eval
# ===========================================================================

class TestLLMEval:

    def test_llm_eval_output_parsed(self):
        pdef = one_plan("""
def p():
    user_id: str = 'u1'
    @state
    def start():
        choice: str = llm_eval(
            infer(user_id),
            hint='Pick a valid option',
            ensures="choice != ''"
        )
        goto(done)
    accepting(done)
""")
        llm_t = [t for t in pdef.transitions if t.llm_eval_def is not None]
        assert len(llm_t) == 1
        ldef = llm_t[0].llm_eval_def
        assert ldef.outputs[0].name == "choice"
        assert ldef.outputs[0].type == "str"
        assert ldef.hint == "Pick a valid option"
        assert "choice != ''" in ldef.ensures

    def test_llm_eval_context_args(self):
        pdef = one_plan("""
def p():
    a: int = 1
    b: int = 2
    @state
    def start():
        r: int = llm_eval(
            infer(a, b),
            hint='compute something',
            ensures='r > 0'
        )
        goto(done)
    accepting(done)
""")
        ldef = pdef.transitions[0].llm_eval_def
        assert "a" in ldef.args
        assert "b" in ldef.args

    def test_llm_eval_goto_recorded(self):
        pdef = one_plan("""
def p():
    @state
    def start():
        v: str = llm_eval(
            infer(),
            hint='compute',
            ensures="v != ''"
        )
        goto(target)
    accepting(target)
""")
        t = [t for t in pdef.transitions if t.llm_eval_def is not None][0]
        assert t.dst == "target"

    def test_llm_eval_update_map(self):
        pdef = one_plan("""
def p():
    @state
    def start():
        choice: str = llm_eval(
            infer(),
            hint='choose',
            ensures="choice != ''"
        )
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        assert t.update["choice"] == "$__result__"

    def test_llm_eval_ensures_as_expression(self):
        """ensures= can be a raw Python expression (not just a string)."""
        pdef = one_plan("""
def p():
    @state
    def start():
        flight: str = llm_eval(
            infer(),
            hint='Pick a flight',
            ensures=len(flight) > 0 and flight != 'cancelled',
        )
        goto(done)
    accepting(done)
""")
        ldef = pdef.transitions[0].llm_eval_def
        # Should have been converted from Python AST to DSL string
        assert "seq_len(flight) > 0" in ldef.ensures
        assert "flight != 'cancelled'" in ldef.ensures
        assert " AND " in ldef.ensures or " and " in ldef.ensures

    def test_llm_eval_multi_output(self):
        """Multi-output llm_eval via bare annotations + tuple unpacking."""
        pdef = one_plan("""
def p():
    order: str = 'o1'
    @state
    def extract():
        item_ids: list[str]
        product_ids: list[str]
        item_ids, product_ids = llm_eval(
            infer(order),
            hint='Extract IDs',
            ensures='len(item_ids) > 0'
        )
        goto(done)
    accepting(done)
""")
        t = [t for t in pdef.transitions if t.llm_eval_def is not None][0]
        ldef = t.llm_eval_def
        assert len(ldef.outputs) == 2
        assert ldef.outputs[0].name == "item_ids"
        assert ldef.outputs[0].type == "list[str]"
        assert ldef.outputs[1].name == "product_ids"
        assert ldef.outputs[1].type == "list[str]"
        # Update map uses $__result__._f_<name> for multi-output
        assert t.update["item_ids"] == "$__result__._f_item_ids"
        assert t.update["product_ids"] == "$__result__._f_product_ids"

    def test_llm_eval_multi_output_missing_annotation_raises(self):
        """Tuple unpacking without preceding type annotations is rejected."""
        with pytest.raises(ValueError, match="preceding type annotation"):
            one_plan("""
def p():
    order: str = 'o1'
    @state
    def extract():
        item_ids, product_ids = llm_eval(
            infer(order),
            hint='Extract IDs',
            ensures='len(item_ids) > 0'
        )
        goto(done)
    accepting(done)
""")


# ===========================================================================
# foreach
# ===========================================================================

class TestForeach:

    def test_foreach_basic(self):
        pdef = one_plan("""
def p():
    ids: list[str] = []
    @state
    def start():
        results = for_each(id, ids,
            do=fetch(id))
        goto(done)
    accepting(done)
""")
        foreach_t = [t for t in pdef.transitions if t.foreach_def is not None]
        assert len(foreach_t) == 1
        fdef = foreach_t[0].foreach_def
        assert fdef.elem_var == "id"
        assert fdef.action == "fetch"
        assert fdef.result_var == "results"
        assert fdef.elem_guard is None

    def test_foreach_with_elem_guard(self):
        pdef = one_plan("""
def p():
    ids: list[str] = []
    @state
    def start():
        results = for_each(id, ids,
            when=id != '',
            do=fetch(id))
        goto(done)
    accepting(done)
""")
        fdef = pdef.transitions[0].foreach_def
        assert fdef.elem_guard is not None
        assert "id != ''" in fdef.elem_guard

    def test_foreach_list_expr(self):
        pdef = one_plan("""
def p():
    items: list[str] = []
    @state
    def start():
        results = for_each(x, items,
            do=fetch(x))
        goto(done)
    accepting(done)
""")
        fdef = pdef.transitions[0].foreach_def
        assert "items" in fdef.list_expr


# ===========================================================================
# invoke with match/case
# ===========================================================================

class TestInvoke:

    def test_invoke_match_accepted_halted(self):
        pdef = one_plan("""
def p():
    rid: str = 'r1'
    uses(cancel_reservation)
    @state
    def try_cancel():
        match invoke(cancel_reservation, rid):
            case accepted(refund_amount):
                amount = refund_amount
                goto(refund)
            case halted():
                goto(manual_review)
    accepting(refund)
    halting(manual_review)
""")
        from_try = [t for t in pdef.transitions if t.src == "try_cancel"]
        assert len(from_try) == 2

        acc = [t for t in from_try if t.invoke_outcome == "accepted"]
        assert len(acc) == 1
        assert acc[0].dst == "refund"
        assert acc[0].invoke_output_bindings == ["refund_amount"]
        assert "amount" in acc[0].update

        halt = [t for t in from_try if t.invoke_outcome == "halted"]
        assert len(halt) == 1
        assert halt[0].dst == "manual_review"

    def test_match_case_goto_must_be_last(self):
        """Statements after goto() in a match case are rejected."""
        with pytest.raises(ValueError, match="goto.*last"):
            one_plan("""
def p():
    rid: str = 'r1'
    uses(sub)
    @state
    def start():
        match invoke(sub, rid):
            case accepted(r):
                goto(done)
                x = 5            # ERROR: stmt after goto
            case halted():
                goto(err)
    accepting(done)
    halting(err)
""")

    def test_match_case_multiple_goto_rejected(self):
        """More than one goto() per case body is rejected."""
        with pytest.raises(ValueError, match="[Mm]ultiple goto"):
            one_plan("""
def p():
    rid: str = 'r1'
    uses(sub)
    @state
    def start():
        match invoke(sub, rid):
            case accepted(r):
                goto(a)
                goto(b)
            case halted():
                goto(err)
    accepting(a)
    accepting(b)
    halting(err)
""")

    def test_invoke_match_inside_if_branch(self):
        """match invoke(...) inside an if/else branch — gotos live in case bodies."""
        pdef = one_plan("""
def p():
    rid: str = 'r1'
    ready: bool = True
    uses(cancel_reservation)
    @state
    def try_cancel():
        if ready:
            match invoke(cancel_reservation, rid):
                case accepted(refund_amount):
                    amount = refund_amount
                    goto(refund)
                case halted():
                    goto(manual_review)
        else:
            goto(skip)
    accepting(refund)
    accepting(skip)
    halting(manual_review)
""")
        from_try = [t for t in pdef.transitions if t.src == "try_cancel"]
        # Three transitions: accepted, halted, else(skip)
        assert len(from_try) == 3
        outcomes = {t.invoke_outcome for t in from_try if t.sub_plan_call is not None}
        assert outcomes == {"accepted", "halted"}
        # The outer guard 'ready' should be preserved on the invoke transitions
        invoke_ts = [t for t in from_try if t.sub_plan_call is not None]
        assert all("ready" in (t.guard or "") for t in invoke_ts)
        # else branch
        else_ts = [t for t in from_try if t.sub_plan_call is None]
        assert len(else_ts) == 1
        assert else_ts[0].dst == "skip"
        assert else_ts[0].guard == "otherwise"

    def test_invoke_shorthand(self):
        pdef = one_plan("""
def p():
    aid: str = 'a1'
    uses(validate)
    @state
    def start():
        is_valid = invoke(validate, aid)
        goto(next_state)
    accepting(next_state)
""")
        t = pdef.transitions[0]
        assert t.sub_plan_call is not None
        assert t.sub_plan_call.plan_name == "validate"
        assert t.update.get("is_valid") == "$__result__"
        assert t.invoke_outcome == "accepted"

    def test_invoke_bare(self):
        pdef = one_plan("""
def p():
    uses(do_something)
    @state
    def start():
        invoke(do_something)
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        assert t.sub_plan_call is not None
        assert t.sub_plan_call.plan_name == "do_something"
        assert t.invoke_outcome == "accepted"


# ===========================================================================
# Multiple plans
# ===========================================================================

class TestMultiplePlans:

    def test_two_plans_parsed(self):
        plans = parse_plans_py("""
def alpha():
    @state
    def start():
        goto(done)
    accepting(done)

def beta():
    x: int = 1
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert "alpha" in plans
        assert "beta" in plans
        assert plans["beta"].variables.get("x") == "int"

    def test_duplicate_name_raises(self):
        with pytest.raises(ValueError, match="[Dd]uplicate"):
            parse_plans_py("""
def dup():
    @state
    def start():
        goto(done)
    accepting(done)

def dup():
    @state
    def start():
        goto(done)
    accepting(done)
""")


# ===========================================================================
# Error cases
# ===========================================================================

class TestErrors:

    def test_missing_goto_raises(self):
        with pytest.raises(ValueError, match="goto"):
            one_plan("""
def p():
    @state
    def start():
        call(foo)
""")

    def test_statements_before_if_raises(self):
        with pytest.raises(ValueError, match="before if"):
            one_plan("""
def p():
    x: int = 5
    @state
    def start():
        call(foo, x)
        if x > 0:
            goto(done)
        else:
            goto(err)
    accepting(done)
    halting(err)
""")

    def test_multiple_calls_raises(self):
        with pytest.raises(ValueError, match="[Mm]ultiple"):
            one_plan("""
def p():
    @state
    def start():
        x = call(f, x)
        y = call(g, y)
        goto(done)
    accepting(done)
""")

    def test_goto_not_last_raises(self):
        with pytest.raises(ValueError, match="goto.*last|last.*goto"):
            one_plan("""
def p():
    @state
    def start():
        goto(done)
        x = 5
    accepting(done)
""")

    def test_assignments_before_if_raises(self):
        with pytest.raises(ValueError, match="before if.*not allowed|statements before"):
            one_plan("""
def p():
    x: int = 5
    @state
    def start():
        total = 0
        if x > 0:
            total = x
            goto(done)
        else:
            goto(err)
    accepting(done)
    halting(err)
""")

    def test_update_before_call_raises(self):
        with pytest.raises(ValueError, match="[Uu]pdate.*after|after.*call"):
            one_plan("""
def p():
    @state
    def start():
        y = 5
        call(foo, y)
        goto(done)
    accepting(done)
""")

    def test_llm_eval_missing_hint_raises(self):
        with pytest.raises(ValueError, match="hint"):
            one_plan("""
def p():
    @state
    def start():
        v: str = llm_eval(
            infer(),
            ensures="v != ''"
        )
        goto(done)
    accepting(done)
""")

    def test_llm_eval_missing_ensures_raises(self):
        with pytest.raises(ValueError, match="ensures"):
            one_plan("""
def p():
    @state
    def start():
        v: str = llm_eval(
            infer(),
            hint='compute'
        )
        goto(done)
    accepting(done)
""")

    def test_foreach_bare_raises(self):
        with pytest.raises(ValueError, match="assign|variable"):
            one_plan("""
def p():
    ids: list[str] = []
    @state
    def start():
        for_each(id, ids, do=fetch(id))
        goto(done)
    accepting(done)
""")

    def test_state_with_params_raises(self):
        with pytest.raises(ValueError, match="parameter"):
            one_plan("""
def p():
    @state
    def start(x):
        goto(done)
    accepting(done)
""")

    def test_invalid_python_raises(self):
        with pytest.raises(SyntaxError):
            parse_plans_py("def p(: invalid syntax")

    def test_unsupported_statement_raises(self):
        with pytest.raises(ValueError, match="[Uu]nsupported|[Uu]nexpected"):
            one_plan("""
def p():
    @state
    def start():
        while True:
            pass
        goto(done)
    accepting(done)
""")


# ===========================================================================
# Pythonic expression integration (guards/updates use Python syntax)
# ===========================================================================

class TestPythonicExpressions:
    """Test that Python expressions in guards and updates are correctly converted."""

    def test_len_in_guard(self):
        pdef = one_plan("""
def p():
    items: list[int] = [1, 2, 3]
    @state
    def start():
        if len(items) >= 1:
            goto(process)
        else:
            goto(empty)
    accepting(process)
    halting(empty)
""")
        t = [t for t in pdef.transitions if t.dst == "process"][0]
        assert "seq_len(items) >= 1" in t.guard

    def test_in_operator_in_guard(self):
        pdef = one_plan("""
def p():
    valid: list[str] = ['a', 'b']
    x: str = 'a'
    @state
    def start():
        if x in valid:
            goto(ok)
        else:
            goto(err)
    accepting(ok)
    halting(err)
""")
        t = [t for t in pdef.transitions if t.dst == "ok"][0]
        assert "seq_contains(valid, x)" in t.guard

    def test_ternary_in_update(self):
        pdef = one_plan("""
def p():
    x: int = 5
    @state
    def start():
        status = 'yes' if x > 0 else 'no'
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        assert "ite(x > 0, 'yes', 'no')" in t.update["status"]

    def test_list_literal_in_initial_ctx(self):
        pdef = one_plan("""
def p():
    items: list[int] = [1, 2, 3]
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert pdef.initial_ctx["items"] == "make_seq(1, 2, 3)"

    def test_bool_true_in_initial_ctx(self):
        pdef = one_plan("""
def p():
    flag: bool = True
    @state
    def start():
        goto(done)
    accepting(done)
""")
        assert pdef.initial_ctx["flag"] == "true"

    def test_list_comprehension_in_update(self):
        pdef = one_plan("""
def p():
    items: list[int] = []
    @state
    def start():
        doubled = [x * 2 for x in items]
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        assert "seq_map(x -> x * 2, items)" in t.update["doubled"]


# ===========================================================================
# normalize_expr_string (ensures string conversion)
# ===========================================================================

class TestNormalizeExprString:
    """Test that Python expression strings are normalized to DSL form."""

    def test_all_generator(self):
        result = normalize_expr_string("all(price > 0 for price in economy_prices)")
        assert "seq_all(price -> price > 0, economy_prices)" == result

    def test_any_generator(self):
        result = normalize_expr_string("any(s == 'cancelled' for s in statuses)")
        assert "seq_any(s -> s == 'cancelled', statuses)" == result

    def test_len_call(self):
        result = normalize_expr_string("len(flight_number) > 0")
        assert "seq_len(flight_number) > 0" == result

    def test_compound_expression(self):
        result = normalize_expr_string(
            "len(economy_prices) == len(reservation.flights) and all(price > 0 for price in economy_prices)"
        )
        assert "seq_len(economy_prices) == seq_len(reservation.flights)" in result
        assert "seq_all(price -> price > 0, economy_prices)" in result

    def test_already_dsl_passthrough(self):
        """DSL syntax with -> arrow can't be parsed as Python; returned as-is."""
        dsl = "seq_all(x -> x > 0, items)"
        assert normalize_expr_string(dsl) == dsl

    def test_simple_comparison(self):
        assert normalize_expr_string("x != ''") == "x != ''"

    def test_in_operator(self):
        result = normalize_expr_string("reservation_id in user.reservations")
        assert "seq_contains(user.reservations, reservation_id)" == result

    def test_empty_string(self):
        assert normalize_expr_string("") == ""

    def test_llm_eval_ensures_normalized(self):
        """Ensures strings in llm_eval are auto-normalized during parsing."""
        pdef = one_plan("""
def p():
    items: list[int] = [1, 2, 3]
    @state
    def start():
        total: int = llm_eval(
            infer(items),
            hint='Sum the items',
            ensures='all(x > 0 for x in items) and len(items) > 0'
        )
        goto(done)
    accepting(done)
""")
        ldef = pdef.transitions[0].llm_eval_def
        assert "seq_all" in ldef.ensures
        assert "seq_len" in ldef.ensures


# ===========================================================================
# Batch error reporting — one parse pass should surface every structural
# mistake so the planner's retry loop can fix all instances in one round.
# ===========================================================================

class TestBatchErrorReporting:
    """Regression: parse_plans_py aggregates structural errors across states.

    Background
    ----------
    Historically the parser failed on the first `raise _error(...)`.  When an
    LLM made the same mistake in many states (e.g. "update before action" in
    process_1..process_6), the retry loop had to fix one state at a time,
    often running out of retries before the plan was clean.  parse_plans_py
    now collects per-branch / per-state errors and raises them together.
    """

    def _raise(self, source: str):
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py(source)
        return str(exc_info.value)

    def test_recurring_update_before_action_in_three_states(self):
        """All three sites surface in the same exception message."""
        msg = self._raise("""
def p():
    items: list[str] = []
    @state
    def process_1():
        if len(items) >= 1:
            x_1 = items[0]
            y_1 = call(upper, x_1)
            goto(process_2)
        else:
            goto(done)
    @state
    def process_2():
        if len(items) >= 2:
            x_2 = items[1]
            y_2 = call(upper, x_2)
            goto(process_3)
        else:
            goto(done)
    @state
    def process_3():
        if len(items) >= 3:
            x_3 = items[2]
            y_3 = call(upper, x_3)
            goto(done)
        else:
            goto(done)
    accepting(done)
""")
        # Aggregated header, all three state labels, all three lines
        assert "issues found" in msg
        assert msg.count("updates must come after the tool call") == 3
        assert "process_1" in msg
        assert "process_2" in msg
        assert "process_3" in msg

    def test_mixed_violations_in_one_raise(self):
        """Two different rule violations surface together."""
        msg = self._raise("""
def p():
    items: list[str] = []
    @state
    def bad_ordering():
        if len(items) >= 1:
            x = items[0]
            y = call(upper, x)
            goto(done)
        else:
            goto(done)
    @state
    def too_many_actions():
        if len(items) >= 1:
            a = call(upper, items[0])
            b = call(upper, items[0])
            goto(done)
        else:
            goto(done)
    accepting(done)
""")
        assert "issues found" in msg
        assert "updates must come after the tool call" in msg
        assert "Multiple actions in state" in msg
        assert "bad_ordering" in msg
        assert "too_many_actions" in msg

    def test_if_and_else_both_broken_in_one_state(self):
        """Per-branch batching: both arms of the same state are reported."""
        msg = self._raise("""
def p():
    items: list[str] = []
    @state
    def s():
        if len(items) >= 1:
            x = items[0]
            y = call(upper, x)
            goto(done)
        else:
            z = items[0]
            w = call(upper, z)
            goto(done)
    accepting(done)
""")
        assert msg.count("updates must come after the tool call") == 2
        assert "branch 'if" in msg
        assert "branch 'else'" in msg

    def test_clean_plan_still_succeeds(self):
        """Batching doesn't interfere with the happy path."""
        pdef = one_plan("""
def p():
    @state
    def s():
        x = call(fetch, 'id')
        goto(done)
    accepting(done)
""")
        assert pdef.name == "p"
        assert len(pdef.transitions) == 1

    def test_single_error_still_labeled(self):
        """One violation still produces a useful, localized message."""
        msg = self._raise("""
def p():
    items: list[str] = []
    @state
    def only():
        if len(items) >= 1:
            x = items[0]
            y = call(upper, x)
            goto(done)
        else:
            goto(done)
    accepting(done)
""")
        # Either aggregated (1 issue) or legacy format — both must name the site.
        assert "updates must come after the tool call" in msg
        assert "only" in msg


# ===========================================================================
# Planner error-formatter integration with batched parse messages
# ===========================================================================

class TestPlannerFormatterBatching:
    """_format_parse_error dedupes fix blurbs across repeated sub-errors."""

    def test_recurring_pattern_single_fix_blurb(self):
        from soteria.api.planner import _format_parse_error

        source = """
def p():
    items: list[str] = []
    @state
    def a():
        if len(items) >= 1:
            x = items[0]
            y = call(upper, x)
            goto(done)
        else:
            goto(done)
    @state
    def b():
        if len(items) >= 1:
            x = items[0]
            y = call(upper, x)
            goto(done)
        else:
            goto(done)
    accepting(done)
"""
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py(source)
        formatted = _format_parse_error(exc_info.value)
        # Every site still listed in the original error …
        assert formatted.count("updates must come after the tool call") >= 2
        # … but the fix blurb appears only once.
        assert formatted.count("**Fix:** Statement ordering inside a branch") == 1
        # And the composed message explicitly tells the LLM to fix every site,
        # naming the total count up front.
        assert "FIX ALL 2 ISSUES IN THIS RETRY" in formatted
        assert "only patches a subset" in formatted

    def test_fix_all_directive_absent_when_single_issue(self):
        """A single violation shouldn't get the multi-issue directive."""
        from soteria.api.planner import _format_parse_error

        source = """
def p():
    items: list[str] = []
    @state
    def only():
        if len(items) >= 1:
            x = items[0]
            y = call(upper, x)
            goto(done)
        else:
            goto(done)
    accepting(done)
"""
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py(source)
        formatted = _format_parse_error(exc_info.value)
        assert "FIX ALL" not in formatted

    def test_mixed_fixes_both_emitted(self):
        from soteria.api.planner import _format_parse_error

        source = """
def p():
    items: list[str] = []
    @state
    def a():
        if len(items) >= 1:
            x = items[0]
            y = call(upper, x)
            goto(done)
        else:
            goto(done)
    @state
    def b():
        if len(items) >= 1:
            u = call(upper, items[0])
            v = call(upper, items[0])
            goto(done)
        else:
            goto(done)
    accepting(done)
"""
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py(source)
        formatted = _format_parse_error(exc_info.value)
        assert "Fixes (apply each" in formatted
        assert "Statement ordering inside a branch" in formatted
        assert "at most ONE call/invoke/llm_eval/for_each" in formatted


# ===========================================================================
# Post-action updates are preserved across all action kinds.
#
# Regression: prior to the fix in _parse_branch + _parse_llm_eval /
# _parse_foreach, update assignments that came after an llm_eval or
# for_each action were silently dropped from the resulting TransitionDef,
# causing dataflow analysis to falsely report those variables as
# undefined further down the plan.
# ===========================================================================

class TestPostActionUpdatesPreserved:
    def test_post_llm_eval_updates_recorded(self):
        pdef = one_plan("""
def p():
    user_id: str = 'u1'
    @state
    def s():
        passenger: str
        selected_date: str
        passenger, selected_date = llm_eval(
            infer(user_id),
            hint='pick',
            ensures=passenger != '',
        )
        total_price = 100
        flights = passenger
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        keys = set(t.update.keys())
        # llm_eval outputs AND post-action updates must all be present.
        assert {"passenger", "selected_date", "total_price", "flights"} <= keys
        assert t.update["total_price"] == "100"
        assert t.update["flights"] == "passenger"

    def test_post_for_each_updates_recorded(self):
        pdef = one_plan("""
def p():
    items: list[str] = []
    @state
    def s():
        results = for_each(e, items, do=upper(e))
        summary = results
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        keys = set(t.update.keys())
        assert "summary" in keys
        assert t.foreach_def is not None

    def test_single_output_llm_eval_post_update(self):
        pdef = one_plan("""
def p():
    user_id: str = 'u1'
    @state
    def s():
        picked: str = llm_eval(
            infer(user_id),
            hint='pick',
            ensures=picked != '',
        )
        copy_of_picked = picked
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        # Single-output llm_eval maps its output to $__result__, and the
        # post-action assignment is appended.
        assert t.update["picked"] == "$__result__"
        assert t.update["copy_of_picked"] == "picked"

    def test_post_llm_eval_update_shadowing_still_ok(self):
        """Post-update variables independent of outputs must flow cleanly."""
        pdef = one_plan("""
def p():
    x: int = 0
    @state
    def s():
        picked: int = llm_eval(
            infer(x),
            hint='choose',
            ensures=picked >= 0,
        )
        doubled = picked + picked
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        assert "doubled" in t.update
        # The captured output name is not the result alias for llm_eval;
        # the post-update references `picked` directly (not rewritten to
        # $__result__).
        assert "picked" in t.update["doubled"]


# ===========================================================================
# Aggregator edge cases
# ===========================================================================

class TestAggregatorEdgeCases:
    def test_single_issue_aggregated_no_directive(self):
        """Single issue surfaces through the aggregator but without the FIX ALL directive."""
        from soteria.api.planner import _format_parse_error
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py("""
def p():
    items: list[str] = []
    @state
    def s():
        if len(items) >= 1:
            x = items[0]
            y = call(upper, x)
            goto(done)
        else:
            goto(done)
    accepting(done)
""")
        formatted = _format_parse_error(exc_info.value)
        # Single-issue aggregation still reads "1 issue found" (singular)
        assert "1 issue found" in str(exc_info.value)
        # But no multi-issue directive for a single site.
        assert "FIX ALL" not in formatted

    def test_invoke_match_with_broken_case_still_aggregated(self):
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py("""
def p():
    x: int = 0
    @state
    def s():
        match invoke(sub, x):
            case bogus():
                goto(done)
    accepting(done)
""")
        msg = str(exc_info.value)
        assert "issue found" in msg
        assert "bogus" in msg

    def test_inline_match_in_if_branch_both_cases_aggregated(self):
        """Per-case errors inside a ``match invoke(...)`` nested in an
        if-branch surface individually, not collapsed to one
        'branch failed' entry.

        Regression: `_parse_branch` used to call `_parse_invoke_match`
        without the collector, so broken `case accepted(...)` and
        broken `case halted()` in the same inline match showed up as
        a single branch-level entry.
        """
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py("""
def p():
    x: int = 0
    @state
    def s():
        if x > 0:
            match invoke(sub, x):
                case bogus1():
                    goto(done)
                case bogus2():
                    goto(done)
        else:
            goto(done)
    accepting(done)
""")
        msg = str(exc_info.value)
        # Both bogus outcomes should appear in the aggregated error.
        assert "bogus1" in msg
        assert "bogus2" in msg
        # And the header count reflects two issues, not one.
        assert "2 issues" in msg

    def test_plan_level_error_surfaces_via_aggregator(self):
        """Errors that escape the body-stmt wrapper still appear aggregated."""
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py("""
def p(missing_annotation):
    @state
    def s():
        goto(done)
    accepting(done)
""")
        msg = str(exc_info.value)
        assert "issue found" in msg
        assert "missing_annotation" in msg or "type annotation" in msg

    def test_errors_across_multiple_plans_aggregated(self):
        """When two separate plans each have a structural error, both surface together."""
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py("""
def alpha():
    items: list[str] = []
    @state
    def s():
        if len(items) >= 1:
            x = items[0]
            y = call(upper, x)
            goto(done)
        else:
            goto(done)
    accepting(done)

def beta():
    items: list[str] = []
    @state
    def s():
        if len(items) >= 1:
            x = items[0]
            y = call(upper, x)
            goto(done)
        else:
            goto(done)
    accepting(done)
""")
        msg = str(exc_info.value)
        assert "2 issues found" in msg
        assert "alpha" in msg
        assert "beta" in msg


# ===========================================================================
# Guard-variable extractor: type names must not be reported as variables
# ===========================================================================

class TestGuardVariableExtractorTypeNames:
    def test_type_name_in_guard_not_flagged(self):
        """Union3_*.is_ctor(x) in a guard must not produce a 'may not be defined' diag."""
        from soteria.utils.compile import _extract_guard_variables
        vars_ = _extract_guard_variables(
            "Union3_CreditCard_GiftCard_Certificate.is_mid(payment[gift_id])",
            known_type_names={"Union3_CreditCard_GiftCard_Certificate"},
        )
        # Only runtime values should remain.
        assert "Union3_CreditCard_GiftCard_Certificate" not in vars_
        assert "payment" in vars_
        assert "gift_id" in vars_

    def test_unknown_type_name_still_reported(self):
        """Without the known_type_names set, the identifier is (pessimistically) kept."""
        from soteria.utils.compile import _extract_guard_variables
        vars_ = _extract_guard_variables(
            "Mystery.is_ctor(x)",
        )
        assert "Mystery" in vars_


# ===========================================================================
# Match-invoke: branch-level statements alongside the match are rejected
# ===========================================================================

class TestMatchInvokeBranchLevelRejection:
    """Prior behaviour silently dropped branch-level updates/gotos next to a
    `match invoke(...)`.  They are now rejected with a clear error so the
    LLM learns to place them inside the appropriate case body."""

    def test_post_match_update_rejected(self):
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py("""
def p():
    user_id: str = 'u1'
    @state
    def s():
        if True:
            match invoke(sub, user_id):
                case accepted(r):
                    goto(next1)
                case halted():
                    goto(fail)
            x = 5
            goto(unused)
        else:
            goto(other)
    accepting(next1)
    halting(fail)
    accepting(other)
""")
        msg = str(exc_info.value)
        assert "statements at branch level alongside" in msg
        assert "match invoke" in msg

    def test_solo_match_form_still_works(self):
        """The canonical shape — match alone in its branch — must remain valid."""
        pdef = one_plan("""
def p():
    user_id: str = 'u1'
    @state
    def s():
        if True:
            match invoke(sub, user_id):
                case accepted(r):
                    goto(next1)
                case halted():
                    goto(fail)
        else:
            goto(other)
    accepting(next1)
    halting(fail)
    accepting(other)
""")
        dst_set = {t.dst for t in pdef.transitions if t.src == "s"}
        assert {"next1", "fail", "other"} <= dst_set

    def test_planner_formatter_suggests_case_body(self):
        """The planner's fix-blurb table recognises the new error."""
        from soteria.api.planner import _format_parse_error
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py("""
def p():
    user_id: str = 'u1'
    @state
    def s():
        if True:
            match invoke(sub, user_id):
                case accepted(r):
                    goto(next1)
                case halted():
                    goto(fail)
            x = 5
            goto(unused)
        else:
            goto(other)
    accepting(next1)
    halting(fail)
    accepting(other)
""")
        formatted = _format_parse_error(exc_info.value)
        assert "case accepted" in formatted
        assert "case halted" in formatted


# ===========================================================================
# Action-output shadowing: post-updates cannot reassign llm_eval outputs
# ===========================================================================

class TestActionOutputShadowing:
    """A post-action update that reuses a name claimed by the action's
    output would silently discard the model's value.  Caught explicitly."""

    def test_single_output_llm_eval_shadow_rejected(self):
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py("""
def p():
    user_id: str = 'u1'
    @state
    def s():
        picked: str = llm_eval(
            infer(user_id),
            hint='x',
            ensures=picked != '',
        )
        picked = 'override'
        goto(done)
    accepting(done)
""")
        msg = str(exc_info.value)
        assert "silently overwrite" in msg
        assert "'picked'" in msg

    def test_multi_output_llm_eval_shadow_rejected(self):
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py("""
def p():
    user_id: str = 'u1'
    @state
    def s():
        a: str
        b: str
        a, b = llm_eval(
            infer(user_id),
            hint='x',
            ensures=a != '' and b != '',
        )
        a = 'override_a'
        goto(done)
    accepting(done)
""")
        msg = str(exc_info.value)
        assert "silently overwrite" in msg
        assert "'a'" in msg

    def test_post_update_with_different_name_still_ok(self):
        """Only same-name shadowing is rejected; derived variables are fine."""
        pdef = one_plan("""
def p():
    user_id: str = 'u1'
    @state
    def s():
        picked: str = llm_eval(
            infer(user_id),
            hint='x',
            ensures=picked != '',
        )
        derived = picked
        goto(done)
    accepting(done)
""")
        t = pdef.transitions[0]
        assert t.update["picked"] == "$__result__"
        assert t.update["derived"] == "picked"

    def test_planner_formatter_suggests_rename(self):
        """The planner's fix-blurb table recognises the new error."""
        from soteria.api.planner import _format_parse_error
        with pytest.raises(ValueError) as exc_info:
            parse_plans_py("""
def p():
    user_id: str = 'u1'
    @state
    def s():
        picked: str = llm_eval(
            infer(user_id),
            hint='x',
            ensures=picked != '',
        )
        picked = 'override'
        goto(done)
    accepting(done)
""")
        formatted = _format_parse_error(exc_info.value)
        assert "Rename" in formatted or "rename" in formatted
