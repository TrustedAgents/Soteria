"""Unit tests for path-sensitive variable analysis in compile.py.

Tests _extract_guard_variables() and _check_path_variable_definitions()
to verify:
1. Lambda parameters in HOFs (seq_any, seq_all, etc.) are excluded
2. foreach-assigned variables are tracked correctly
3. llm_eval-assigned variables are tracked correctly
4. True positives: variables used before assignment are flagged
"""
from __future__ import annotations

import pytest

from soteria.utils.dsl_parser import parse_plans
from soteria.utils.compile import (
    _extract_guard_variables,
    _check_path_variable_definitions,
)


# ===========================================================================
# _extract_guard_variables tests
# ===========================================================================

class TestExtractGuardVariables:
    """Test that guard variable extraction correctly handles lambda parameters."""

    def test_lambda_param_excluded_seq_any(self):
        """Lambda param 's' in seq_any should not be extracted as a variable."""
        guard = "seq_any(s -> s == 'delayed', statuses0)"
        vars_ = _extract_guard_variables(guard)
        assert vars_ == {"statuses0"}
        assert "s" not in vars_

    def test_lambda_param_excluded_seq_all(self):
        """Lambda param 'x' in seq_all should not be extracted."""
        guard = "seq_all(x -> x.valid, items)"
        vars_ = _extract_guard_variables(guard)
        assert vars_ == {"items"}
        assert "x" not in vars_

    def test_multiple_lambdas_excluded(self):
        """Multiple lambda params should all be excluded."""
        guard = "seq_any(x -> x.status == 'bad', list1) AND seq_all(y -> y.ok, list2)"
        vars_ = _extract_guard_variables(guard)
        assert vars_ == {"list1", "list2"}
        assert "x" not in vars_
        assert "y" not in vars_

    def test_nested_lambda_use_not_extracted(self):
        """Lambda param used multiple times in body should not be extracted."""
        guard = "seq_any(s -> s.a == 1 AND s.b == 2, items)"
        vars_ = _extract_guard_variables(guard)
        assert vars_ == {"items"}
        assert "s" not in vars_

    def test_simple_variable_reference(self):
        """Simple variable reference without lambda should be extracted."""
        guard = "seq_len(statuses0) > 0"
        vars_ = _extract_guard_variables(guard)
        assert vars_ == {"statuses0"}

    def test_dotted_access_only_base(self):
        """Only base variable should be extracted from dotted access."""
        guard = "user.reservations.count > 0"
        vars_ = _extract_guard_variables(guard)
        assert vars_ == {"user"}
        assert "reservations" not in vars_
        assert "count" not in vars_

    def test_string_literals_excluded(self):
        """Identifiers inside string literals should not be extracted."""
        guard = "name == 'delayed'"
        vars_ = _extract_guard_variables(guard)
        assert vars_ == {"name"}
        assert "delayed" not in vars_

    def test_keywords_excluded(self):
        """Keywords like AND, OR, true should not be extracted."""
        guard = "a AND b OR true"
        vars_ = _extract_guard_variables(guard)
        assert vars_ == {"a", "b"}
        assert "AND" not in vars_
        assert "OR" not in vars_
        assert "true" not in vars_

    def test_builtin_functions_excluded(self):
        """Built-in function names should not be extracted."""
        guard = "seq_len(items) > 0 AND seq_contains(items, x)"
        vars_ = _extract_guard_variables(guard)
        assert vars_ == {"items", "x"}
        assert "seq_len" not in vars_
        assert "seq_contains" not in vars_

    def test_otherwise_returns_empty(self):
        """'otherwise' guard should return empty set."""
        assert _extract_guard_variables("otherwise") == set()

    def test_empty_returns_empty(self):
        """Empty or None guard should return empty set."""
        assert _extract_guard_variables("") == set()

    def test_escaped_apostrophe_in_literal(self):
        """Strings with escaped apostrophes don't leak trailing chars as vars.

        Regression: the naive ``'[^']*'`` regex closed on the escaped
        apostrophe, leaving ``t fly'`` as the remainder — ``t`` then
        looked like an identifier.  The escape-aware pattern matches
        the full literal.
        """
        assert _extract_guard_variables(r"status == 'can\'t fly'") == {"status"}

    def test_quotes_nested_in_other_style(self):
        """Apostrophe inside double-quoted string doesn't leak."""
        assert _extract_guard_variables('status == "can\'t fly"') == {"status"}

    def test_double_quote_nested_in_single(self):
        """Double-quote inside single-quoted string doesn't leak."""
        assert _extract_guard_variables("msg == 'he said \"hi\"'") == {"msg"}

    def test_escaped_double_quote_in_literal(self):
        """Backslash-escaped double-quote doesn't close the literal early."""
        assert _extract_guard_variables(r'msg == "he said \"hi\""') == {"msg"}


# ===========================================================================
# _check_path_variable_definitions tests
# ===========================================================================

class TestCheckPathVariableDefinitions:
    """Test path-sensitive must-be-defined analysis."""

    def test_foreach_variable_tracked(self):
        """Variable assigned via $__foreach_results__ should be tracked as defined.

        In this test, 'check' is only reachable from the path that assigns 'results',
        so 'results' IS defined on all paths reaching 'check' - no error expected.
        """
        plan_text = """
        plan test_foreach {
            inputs { items: list[string] = [] }
            vars { results: list[string] }
            start {
                seq_len(items) >= 1 => {
                    foreach item in items {
                        call process(item)
                    }
                    results = $__foreach_results__
                    goto check
                }
                otherwise => { goto done }
            }
            check {
                seq_len(results) > 0 => { goto done }
                otherwise => { goto done }
            }
            accepting done
        }
        """
        plans = parse_plans(plan_text)
        errors = _check_path_variable_definitions(plans["test_foreach"])
        # 'check' is only reachable from path that assigns 'results', so no error
        assert len(errors) == 0

    def test_foreach_variable_with_lambda_guard(self):
        """Foreach-assigned var used with lambda in guard - no false positive.

        This is the key test case: a foreach loop assigns 'statuses0', then a guard
        uses seq_any(s -> ..., statuses0). The lambda param 's' should NOT be flagged
        as undefined - only external variables should be checked.

        Since 'check_delayed' is only reachable from the path that assigns 'statuses0',
        the variable IS defined on all paths reaching that state.
        """
        plan_text = """
        plan test_foreach_lambda {
            inputs { flights: list[string] = [] }
            vars { statuses0: list[string] }
            start {
                seq_len(flights) >= 1 => {
                    foreach f in flights {
                        call get_status(f)
                    }
                    statuses0 = $__foreach_results__
                    goto check_delayed
                }
                otherwise => { goto done }
            }
            check_delayed {
                seq_any(s -> s == 'delayed', statuses0) => { goto handle_delay }
                otherwise => { goto done }
            }
            accepting done
            accepting handle_delay
        }
        """
        plans = parse_plans(plan_text)
        errors = _check_path_variable_definitions(plans["test_foreach_lambda"])
        # No errors: statuses0 is defined on all paths reaching check_delayed,
        # and lambda param 's' should not cause a false positive
        assert len(errors) == 0

    def test_llm_eval_variable_tracked(self):
        """Variable assigned by llm_eval should be tracked."""
        plan_text = '''
        plan test_llm_eval {
            inputs { context: string = "" }
            vars { choice: string }
            start {
                {
                    llm_eval choice: string = infer(context) {
                        hint "choose option"
                        ensures { choice != "" }
                        goto validate
                    }
                }
            }
            validate {
                choice == "yes" => { goto done }
                otherwise => { goto done }
            }
            accepting done
        }
        '''
        plans = parse_plans(plan_text)
        errors = _check_path_variable_definitions(plans["test_llm_eval"])
        # All paths from start assign 'choice', so no error expected
        assert len(errors) == 0

    def test_unassigned_variable_flagged(self):
        """Variable used in guard but not assigned on all paths should be flagged."""
        plan_text = """
        plan test_unassigned {
            inputs { x: int = 0 }
            vars { result: int }
            start {
                x > 0 => {
                    result = 1
                    goto check
                }
                otherwise => { goto check }
            }
            check {
                result > 0 => { goto done }
                otherwise => { goto done }
            }
            accepting done
        }
        """
        plans = parse_plans(plan_text)
        errors = _check_path_variable_definitions(plans["test_unassigned"])
        assert len(errors) == 1
        assert "result" in errors[0]
        assert "may not be defined on all paths" in errors[0]

    def test_input_variable_always_defined(self):
        """Input variables are always defined and should not be flagged."""
        plan_text = """
        plan test_input {
            inputs { user_id: string = "u1" }
            start {
                user_id != "" => { goto done }
                otherwise => { goto done }
            }
            accepting done
        }
        """
        plans = parse_plans(plan_text)
        errors = _check_path_variable_definitions(plans["test_input"])
        assert len(errors) == 0

    def test_initialized_variable_always_defined(self):
        """Variables initialized in inputs block should not be flagged.

        Note: The DSL only supports initial values in the 'inputs' block,
        not in the 'vars' block.
        """
        plan_text = """
        plan test_initialized {
            inputs { count: int = 0 }
            start {
                count >= 0 => { goto done }
                otherwise => { goto done }
            }
            accepting done
        }
        """
        plans = parse_plans(plan_text)
        errors = _check_path_variable_definitions(plans["test_initialized"])
        assert len(errors) == 0

    def test_all_paths_assign_no_error(self):
        """Variable assigned on ALL paths should not be flagged."""
        plan_text = """
        plan test_all_paths {
            inputs { x: int = 0 }
            vars { result: int }
            start {
                x > 0 => {
                    result = 1
                    goto check
                }
                otherwise => {
                    result = 0
                    goto check
                }
            }
            check {
                result >= 0 => { goto done }
                otherwise => { goto done }
            }
            accepting done
        }
        """
        plans = parse_plans(plan_text)
        errors = _check_path_variable_definitions(plans["test_all_paths"])
        assert len(errors) == 0
