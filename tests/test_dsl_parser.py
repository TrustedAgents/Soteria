"""Unit tests for the Plan DSL text parser.

Tests parse_plans() and the PlanDef it produces — no Z3 compilation,
no tool registry, no airline domain required.
"""

import pytest

from soteria.utils.dsl_parser import parse_plans
from soteria.utils.schemas import PlanDef, TransitionDef


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def one_plan(text: str) -> PlanDef:
    """Parse text containing exactly one plan and return its PlanDef."""
    plans = parse_plans(text)
    assert len(plans) == 1, f"Expected 1 plan, got {list(plans)}"
    return list(plans.values())[0]


# ===========================================================================
# Basic structure
# ===========================================================================

class TestBasicStructure:

    def test_plan_name_is_dict_key(self):
        """The plan name is the key in the returned dict (pdef.name is not used for lookup)."""
        plans = parse_plans("""
        plan my_plan {
            inputs { }
            start { { goto done } }
            accepting done
        }
        """)
        assert "my_plan" in plans

    def test_initial_state_is_first_state(self):
        pdef = one_plan("""
        plan p {
            inputs { }
            start { { goto done } }
            accepting done
        }
        """)
        assert pdef.initial_state == "start"

    def test_accepting_recorded(self):
        pdef = one_plan("""
        plan p {
            inputs { }
            start { { goto done } }
            accepting done
        }
        """)
        assert "done" in pdef.accepting

    def test_halting_recorded(self):
        pdef = one_plan("""
        plan p {
            inputs { }
            start { { goto err } }
            halting err
        }
        """)
        assert "err" in pdef.halting

    def test_multiple_accepting_halting(self):
        pdef = one_plan("""
        plan p {
            inputs { x: int = 0 }
            start {
                x > 0 => { goto pos }
                x < 0 => { goto neg }
                otherwise => { goto zero }
            }
            accepting pos
            accepting zero
            halting neg
        }
        """)
        assert "pos" in pdef.accepting
        assert "zero" in pdef.accepting
        assert "neg" in pdef.halting

    def test_states_list(self):
        pdef = one_plan("""
        plan p {
            inputs { }
            start { { goto mid } }
            mid { { goto done } }
            accepting done
        }
        """)
        assert "start" in pdef.states
        assert "mid" in pdef.states


# ===========================================================================
# Input / variable declarations
# ===========================================================================

class TestVariableDeclarations:

    def test_int_input(self):
        # initial_ctx stores raw expression strings, not parsed Python values
        pdef = one_plan("""
        plan p {
            inputs {
                count: int = 5
            }
            start { { goto done } }
            accepting done
        }
        """)
        assert pdef.variables["count"] == "int"
        assert pdef.initial_ctx["count"] == "5"

    def test_string_input(self):
        # String values are stored with their surrounding quotes
        pdef = one_plan("""
        plan p {
            inputs {
                name: string = 'alice'
            }
            start { { goto done } }
            accepting done
        }
        """)
        assert pdef.variables["name"] == "string"
        assert pdef.initial_ctx["name"] == "'alice'"

    def test_bool_input(self):
        pdef = one_plan("""
        plan p {
            inputs {
                flag: bool = true
            }
            start { { goto done } }
            accepting done
        }
        """)
        assert pdef.variables["flag"] == "bool"
        assert "flag" in pdef.initial_ctx

    def test_vars_block(self):
        pdef = one_plan("""
        plan p {
            inputs {
                x: int = 1
            }
            vars { result: int }
            start {
                { result = 0
                  goto done }
            }
            accepting done
        }
        """)
        assert "result" in pdef.variables
        assert pdef.variables["result"] == "int"
        # vars don't have initial values
        assert "result" not in pdef.initial_ctx

    def test_list_input_type(self):
        pdef = one_plan("""
        plan p {
            inputs { ids: list[string] = [] }
            start { { goto done } }
            accepting done
        }
        """)
        assert "ids" in pdef.variables

    def test_input_names_recorded(self):
        pdef = one_plan("""
        plan p {
            inputs {
                user_id: string = 'u1'
                count: int = 3
            }
            start {
                { goto done }
            }
            accepting done
        }
        """)
        assert "user_id" in pdef.input_names
        assert "count" in pdef.input_names

    def test_outputs_block(self):
        pdef = one_plan("""
        plan p {
            inputs {
                x: int = 1
            }
            outputs {
                result: int
            }
            start {
                { result = x
                  goto done }
            }
            accepting done
        }
        """)
        assert "result" in pdef.outputs
        assert pdef.outputs["result"] == "int"

    def test_requires_parsed(self):
        pdef = one_plan("""
        plan p {
            inputs {
                x: int = 5
            }
            requires { x > 0 }
            start { { goto done } }
            accepting done
        }
        """)
        assert len(pdef.requires) == 1
        assert "x > 0" in pdef.requires[0]

    def test_ensures_parsed(self):
        pdef = one_plan("""
        plan p {
            inputs {
                x: int = 5
            }
            outputs {
                result: int
            }
            ensures { result >= x }
            start {
                { result = x
                  goto done }
            }
            accepting done
        }
        """)
        assert len(pdef.ensures) == 1
        assert "result >= x" in pdef.ensures[0]

    def test_uses_parsed(self):
        pdef = one_plan("""
        plan p {
            uses helper
            inputs { }
            start { { goto done } }
            accepting done
        }
        """)
        assert "helper" in pdef.uses

    def test_uses_multiple(self):
        pdef = one_plan("""
        plan p {
            uses helper1, helper2
            inputs { }
            start { { goto done } }
            accepting done
        }
        """)
        assert "helper1" in pdef.uses
        assert "helper2" in pdef.uses


# ===========================================================================
# Transitions
# ===========================================================================

class TestTransitions:

    def test_unconditional_call(self):
        pdef = one_plan("""
        plan p {
            inputs { id: string = 'x' }
            vars { v: int }
            start {
                { call fetch(id)
                  v = $__result__
                  goto done }
            }
            accepting done
        }
        """)
        t = pdef.transitions[0]
        assert t.action == "fetch"
        assert t.src == "start"
        assert t.dst == "done"
        assert t.guard is None
        assert t.update.get("v") == "$__result__"

    def test_guarded_transition(self):
        pdef = one_plan("""
        plan p {
            inputs { x: int = 5 }
            start {
                x > 0 => { goto yes }
                otherwise => { goto no }
            }
            accepting yes
            halting no
        }
        """)
        guarded = [t for t in pdef.transitions if t.dst == "yes"]
        assert len(guarded) == 1
        assert guarded[0].guard is not None
        assert "x > 0" in guarded[0].guard

    def test_otherwise_transition(self):
        pdef = one_plan("""
        plan p {
            inputs { x: int = 0 }
            start {
                x > 10 => { goto hi }
                otherwise => { goto lo }
            }
            accepting hi
            accepting lo
        }
        """)
        otherwise = [t for t in pdef.transitions if t.dst == "lo"]
        assert len(otherwise) == 1
        # otherwise guard is an expression (negation of siblings)
        assert otherwise[0].guard is not None

    def test_multiple_guards_from_same_state(self):
        pdef = one_plan("""
        plan p {
            inputs { x: int = 0 }
            start {
                x > 10  => { goto hi }
                x > 5   => { goto mid }
                otherwise => { goto lo }
            }
            accepting hi
            accepting mid
            halting lo
        }
        """)
        from_start = [t for t in pdef.transitions if t.src == "start"]
        assert len(from_start) == 3

    def test_update_with_expression(self):
        pdef = one_plan("""
        plan p {
            inputs { x: int = 3 }
            vars { y: int }
            start {
                { y = x + 1
                  goto done }
            }
            accepting done
        }
        """)
        t = pdef.transitions[0]
        assert "y" in t.update
        assert "x + 1" in t.update["y"]

    def test_call_with_literal_args(self):
        pdef = one_plan("""
        plan p {
            inputs { }
            vars { result: int }
            start {
                { call fetch('hardcoded')
                  result = $__result__
                  goto done }
            }
            accepting done
        }
        """)
        t = pdef.transitions[0]
        assert t.action == "fetch"
        assert len(t.args) == 1


# ===========================================================================
# llm_eval block
# ===========================================================================

class TestLLMEval:

    def test_llm_eval_output_parsed(self):
        pdef = one_plan("""
        plan p {
            inputs { user_id: string = 'u1' }
            vars { choice: string }
            start {
                {
                    llm_eval choice: string = infer(user_id) {
                        hint 'Pick a valid option'
                        ensures { choice != '' }
                        goto done
                    }
                }
            }
            accepting done
        }
        """)
        llm_t = [t for t in pdef.transitions if t.llm_eval_def is not None]
        assert len(llm_t) == 1
        ldef = llm_t[0].llm_eval_def
        assert ldef.outputs[0].name == "choice"
        assert ldef.outputs[0].type == "string"
        assert ldef.hint == "Pick a valid option"
        assert "choice != ''" in ldef.ensures

    def test_llm_eval_context_args(self):
        pdef = one_plan("""
        plan p {
            inputs { a: int = 1  b: int = 2 }
            vars { r: int }
            start {
                {
                    llm_eval r: int = infer(a, b) {
                        hint 'compute something'
                        ensures { r > 0 }
                        goto done
                    }
                }
            }
            accepting done
        }
        """)
        ldef = pdef.transitions[0].llm_eval_def
        assert "a" in ldef.args
        assert "b" in ldef.args

    def test_llm_eval_with_update(self):
        pdef = one_plan("""
        plan p {
            inputs { user_id: string = 'u1' }
            vars { choice: string  payment_id: string }
            start {
                {
                    llm_eval choice: string = infer(user_id) {
                        hint 'choose'
                        ensures { choice != '' }
                        payment_id = choice
                        goto done
                    }
                }
            }
            accepting done
        }
        """)
        t = pdef.transitions[0]
        assert "payment_id" in t.update

    def test_llm_eval_goto_recorded(self):
        pdef = one_plan("""
        plan p {
            inputs { }
            vars { v: string }
            start {
                {
                    llm_eval v: string = infer() {
                        hint 'compute'
                        ensures { v != '' }
                        goto target
                    }
                }
            }
            accepting target
        }
        """)
        t = [t for t in pdef.transitions if t.llm_eval_def is not None][0]
        assert t.dst == "target"


# ===========================================================================
# foreach block
# ===========================================================================

class TestForeach:

    def test_foreach_basic(self):
        pdef = one_plan("""
        plan p {
            inputs { ids: list[string] = [] }
            vars { results: list[int] }
            start {
                seq_len(ids) >= 1 => {
                    foreach id in ids {
                        call fetch(id)
                    }
                    results = $__foreach_results__
                    goto done
                }
                otherwise => { goto empty }
            }
            accepting done
            halting empty
        }
        """)
        foreach_t = [t for t in pdef.transitions if t.foreach_def is not None]
        assert len(foreach_t) == 1
        fdef = foreach_t[0].foreach_def
        assert fdef.elem_var == "id"
        assert fdef.action == "fetch"
        assert fdef.result_var == "results"
        assert fdef.elem_guard is None  # no 'when' clause

    def test_foreach_with_elem_guard(self):
        pdef = one_plan("""
        plan p {
            inputs { ids: list[string] = [] }
            vars { results: list[int] }
            start {
                {
                    foreach id in ids when id != '' {
                        call fetch(id)
                    }
                    results = $__foreach_results__
                    goto done
                }
            }
            accepting done
        }
        """)
        fdef = pdef.transitions[0].foreach_def
        assert fdef.elem_guard is not None
        assert "id != ''" in fdef.elem_guard

    def test_foreach_list_expr(self):
        pdef = one_plan("""
        plan p {
            inputs { items: list[string] = [] }
            vars { results: list[int] }
            start {
                {
                    foreach x in items {
                        call fetch(x)
                    }
                    results = $__foreach_results__
                    goto done
                }
            }
            accepting done
        }
        """)
        fdef = pdef.transitions[0].foreach_def
        assert "items" in fdef.list_expr


# ===========================================================================
# Multiple plans
# ===========================================================================

class TestMultiplePlans:

    def test_two_plans_parsed(self):
        plans = parse_plans("""
        plan alpha {
            inputs { }
            start { { goto done } }
            accepting done
        }
        plan beta {
            inputs { x: int = 1 }
            start { { goto done } }
            accepting done
        }
        """)
        assert "alpha" in plans
        assert "beta" in plans
        assert plans["beta"].variables.get("x") == "int"

    def test_empty_string_returns_empty(self):
        assert parse_plans("") == {}
        assert parse_plans("   \n  # just a comment\n  ") == {}

    def test_duplicate_name_raises(self):
        with pytest.raises(ValueError, match="[Dd]uplicate"):
            parse_plans("""
            plan dup {
                inputs { } start { { goto done } } accepting done
            }
            plan dup {
                inputs { } start { { goto done } } accepting done
            }
            """)


# ===========================================================================
# Comments
# ===========================================================================

class TestComments:

    def test_line_comments_stripped(self):
        plans = parse_plans("""
        # top-level comment
        plan p {
            inputs {
                x: int = 1
            }
            start {
                # another comment
                { goto done }
            }
            accepting done
        }
        """)
        # Plan name is the dict key
        assert "p" in plans
        pdef = plans["p"]
        assert "x" in pdef.variables

    def test_hash_in_string_not_stripped(self):
        """A '#' inside a quoted string is NOT treated as a comment."""
        pdef = one_plan("""
        plan p {
            inputs {
                tag: string = '#important'
            }
            start { { goto done } }
            accepting done
        }
        """)
        # initial_ctx stores the raw expression string including quotes
        assert pdef.initial_ctx["tag"] == "'#important'"


# ===========================================================================
# Error cases
# ===========================================================================

class TestErrors:

    def test_missing_plan_keyword_raises(self):
        with pytest.raises(ValueError):
            parse_plans("notaplan foo { }")

    def test_unmatched_opening_brace_raises(self):
        with pytest.raises(ValueError):
            parse_plans("""
            plan p {
                inputs { x: int = 1
                start { { goto done } }
                accepting done
            }
            """)
