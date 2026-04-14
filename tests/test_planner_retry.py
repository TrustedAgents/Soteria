"""Unit tests for planner retry-loop improvements.

Tests _error_signature, _escalation_guidance, history capping,
common_mistakes loading, and the retry loop detection logic.
No LLM or tau2 dependencies required.
"""
from __future__ import annotations

import pytest

from soteria.api.agent import _error_signature, _escalation_guidance
from soteria.api.planner import (
    MISTAKES_SUMMARY_PROMPT,
    PLAN_DSL_FORMAT_PROMPT,
    _MAX_HISTORY_ENTRIES,
)
from soteria.api.error_handlers import (
    format_error_feedback,
    get_relevant_mistakes,
    get_error_guidance,
)


# ===========================================================================
# _error_signature — normalization
# ===========================================================================

class TestErrorSignature:
    """Verify that _error_signature produces stable, normalized signatures."""

    def test_strips_z3_variable_suffixes(self):
        e1 = "Type conflict for variable '$__result___$foreach_collect_4603590864'"
        e2 = "Type conflict for variable '$__result___$foreach_collect_4603172944'"
        assert _error_signature(e1) == _error_signature(e2)

    def test_normalizes_state_names(self):
        e1 = "state 'check_eligibility' has infeasible guard"
        e2 = "state 'do_booking' has infeasible guard"
        assert _error_signature(e1) == _error_signature(e2)

    def test_normalizes_transition_paths(self):
        e1 = "Error in transition verify_owner -> check_flown (action='check_no_flown')"
        e2 = "Error in transition lookup_user -> verify_status (action='check_no_flown')"
        assert _error_signature(e1) == _error_signature(e2)

    def test_normalizes_variable_names(self):
        e1 = "variable '$reservation_3' is not defined"
        e2 = "variable '$reservation_7' is not defined"
        assert _error_signature(e1) == _error_signature(e2)

    def test_normalizes_guard_expressions(self):
        e1 = "invoke compensation (guard: user.membership == 'silver') has no 'halted' branch"
        e2 = "invoke compensation (guard: x > 0 AND y != '') has no 'halted' branch"
        assert _error_signature(e1) == _error_signature(e2)

    def test_different_error_types_do_not_match(self):
        e1 = "Type conflict for variable '<V>' at state '<S>'"
        e2 = "has no 'halted' branch at state '<S>'"
        assert _error_signature(e1) != _error_signature(e2)

    def test_truncates_to_200_chars(self):
        long_error = "x" * 500
        assert len(_error_signature(long_error)) == 200

    def test_empty_string(self):
        assert _error_signature("") == ""

    def test_real_invoke_error_from_logs(self):
        """Real error from Haiku benchmark — verify signatures match across states."""
        e1 = (
            "In plan 'main', state 'check_eligibility': invoke compensation "
            "(guard: user.membership == 'silver' OR user.membership == 'gold' "
            "OR reservation.insurance == 'yes' OR reservation.cabin == 'business') "
            "has no 'halted' branch, but 'compensation' declares halting states."
        )
        e2 = (
            "In plan 'main', state 'do_booking': invoke compensation "
            "(guard: x > 0) has no 'halted' branch, but 'compensation' declares "
            "halting states."
        )
        assert _error_signature(e1) == _error_signature(e2)

    def test_real_type_conflict_from_logs(self):
        """Real error from Haiku benchmark — Z3 variable suffixes differ."""
        e1 = (
            "Type conflict for variable '$__result___$foreach_collect_flight_"
            "statuses_6_4603590864' at state 'no_delay_found'"
        )
        e2 = (
            "Type conflict for variable '$__result___$foreach_collect_flight_"
            "statuses_6_4603172944' at state 'no_delay_found'"
        )
        assert _error_signature(e1) == _error_signature(e2)


# ===========================================================================
# _error_signature — edge cases
# ===========================================================================

class TestErrorSignatureEdgeCases:
    """Edge cases that previously caused bugs or could cause false matches."""

    def test_none_input(self):
        """_error_signature(None) should not crash."""
        assert _error_signature(None) == ""

    def test_whitespace_only(self):
        assert _error_signature("   \n\t  ") == ""

    def test_nested_parentheses_in_guard(self):
        """Guard with nested parens must be fully consumed."""
        e1 = "invoke X (guard: (a > 0) AND (b < 10)) has no 'halted' branch"
        e2 = "invoke X (guard: c == 'd') has no 'halted' branch"
        assert _error_signature(e1) == _error_signature(e2)
        # Verify no leftover paren fragments
        sig = _error_signature(e1)
        assert "AND" not in sig, f"Guard content leaked: {sig}"

    def test_deeply_nested_guard(self):
        """Guard with 3 levels of nesting."""
        e = "invoke X (guard: ((a > 0) AND (b < (c + 1)))) has no 'halted' branch"
        sig = _error_signature(e)
        assert "(guard: <G>)" in sig
        assert "a > 0" not in sig

    def test_hyphenated_state_name(self):
        """State names with hyphens should be normalized."""
        e1 = "state 'check-eligibility' has infeasible guard"
        e2 = "state 'do_booking' has infeasible guard"
        assert _error_signature(e1) == _error_signature(e2)

    def test_dotted_state_name(self):
        """State names with dots should be normalized."""
        e1 = "state 'main.check' has infeasible guard"
        e2 = "state 'sub.verify' has infeasible guard"
        assert _error_signature(e1) == _error_signature(e2)

    def test_invoke_prefix_in_transition(self):
        """Transition paths with __invoke__ prefix should be normalized."""
        e1 = "transition __invoke__cancel_flight -> __invoke__cancel_flight_1 failed"
        e2 = "transition lookup -> verify failed"
        assert _error_signature(e1) == _error_signature(e2)

    def test_multiple_state_references(self):
        """All state references in one error should be normalized."""
        e1 = "transition from state 'a' to state 'b': state 'c' is unreachable"
        e2 = "transition from state 'x' to state 'y': state 'z' is unreachable"
        assert _error_signature(e1) == _error_signature(e2)

    def test_multiple_guard_expressions(self):
        """Multiple guard references in one error."""
        e1 = "state 'a' (guard: x > 0) and state 'b' (guard: y < 5)"
        e2 = "state 'c' (guard: z == 1) and state 'd' (guard: w != '')"
        assert _error_signature(e1) == _error_signature(e2)

    def test_no_false_positive_on_short_numbers(self):
        """Short numbers (< 5 digits) should NOT be stripped."""
        e = "expected 42 arguments but got 3"
        sig = _error_signature(e)
        assert "42" in sig
        assert "3" in sig

    def test_preserves_error_category(self):
        """The error type/category should survive normalization."""
        sig = _error_signature("Expression syntax error: something at state 'foo'")
        assert "Expression syntax error" in sig

    def test_guard_at_end_of_string(self):
        """Guard expression at the very end, no text after closing paren."""
        e = "invoke X (guard: a > 0)"
        sig = _error_signature(e)
        assert sig == "invoke X (guard: <G>)"

    def test_no_guard_in_error(self):
        """Errors without guard references should pass through unchanged."""
        e = "unknown variable 'foo' in state 'bar'"
        sig = _error_signature(e)
        assert "guard" not in sig

    def test_unbalanced_guard_does_not_eat_rest_of_string(self):
        """Unbalanced parens in guard should not swallow the error type."""
        e1 = "invoke X (guard: a > 0 has no 'halted' branch"
        e2 = "invoke X (guard: a > 0 missing 'accepted' branch"
        # The part after the guard differs, so signatures should differ
        sig1 = _error_signature(e1)
        sig2 = _error_signature(e2)
        assert sig1 != sig2, f"Unbalanced guard swallowed error: {sig1}"

    def test_empty_guard(self):
        """Empty guard expression: (guard: )."""
        e = "invoke X (guard: ) has no 'halted' branch"
        sig = _error_signature(e)
        assert "(guard: <G>)" in sig
        assert "has no 'halted' branch" in sig


# ===========================================================================
# _error_signature — gen/verify prefix isolation
# ===========================================================================

class TestErrorSignaturePrefixes:
    """Gen and verify error signatures must not cross-match."""

    def test_gen_and_verify_same_error_do_not_match(self):
        error = "Type conflict at state 'foo'"
        gen_sig = "gen:" + _error_signature(error)
        ver_sig = "verify:" + _error_signature(error)
        assert gen_sig != ver_sig

    def test_same_prefix_same_error_matches(self):
        error = "Type conflict at state 'foo'"
        sig1 = "gen:" + _error_signature(error)
        sig2 = "gen:" + _error_signature(error)
        assert sig1 == sig2


# ===========================================================================
# _escalation_guidance — pattern-specific advice
# ===========================================================================

class TestEscalationGuidance:
    """Verify escalation gives pattern-specific, not generic, advice."""

    def test_invoke_missing_halted(self):
        g = _escalation_guidance("has no 'halted' branch", 2)
        assert "INVOKE REQUIRES TWO TRANSITIONS" in g
        assert "invoke_outcome" in g  # inline pattern present

    def test_invoke_missing_accepted(self):
        g = _escalation_guidance("has no 'accepted' branch", 2)
        assert "INVOKE REQUIRES TWO TRANSITIONS" in g

    def test_type_mismatch(self):
        g = _escalation_guidance("sort mismatch in expression", 2)
        assert "CHECK YOUR TYPES" in g

    def test_type_conflict(self):
        g = _escalation_guidance("Type conflict for variable X", 2)
        assert "CHECK YOUR TYPES" in g

    def test_syntax_unexpected_char(self):
        g = _escalation_guidance("Unexpected character at col 34", 2)
        assert "DSL SYNTAX" in g

    def test_syntax_unexpected_token(self):
        g = _escalation_guidance("Unexpected token: Token(PAREN, ')')", 2)
        assert "DSL SYNTAX" in g

    def test_unknown_type_lowercase(self):
        g = _escalation_guidance("unknown type 'list[Reservation]'", 2)
        assert "USE ONLY AVAILABLE TYPES" in g

    def test_unknown_type_uppercase(self):
        g = _escalation_guidance("Unknown type: 'list[Foo]'", 2)
        assert "USE ONLY AVAILABLE TYPES" in g

    def test_generic_fallback(self):
        g = _escalation_guidance("some completely novel error", 2)
        assert "Re-read the error" in g

    # -- False positive prevention --

    def test_halted_in_state_name_does_not_trigger_invoke(self):
        """State named 'halted_done' should NOT trigger invoke advice."""
        g = _escalation_guidance("state 'halted_done' has no outgoing transitions", 2)
        assert "INVOKE REQUIRES" not in g

    def test_accepted_in_state_name_does_not_trigger_invoke(self):
        """State named 'accepted_final' should NOT trigger invoke advice."""
        g = _escalation_guidance("state 'accepted_final' is unreachable", 2)
        assert "INVOKE REQUIRES" not in g

    # -- Ordinals --

    def test_ordinal_2nd(self):
        g = _escalation_guidance("some error", 2)
        assert "2nd time" in g

    def test_ordinal_3rd(self):
        g = _escalation_guidance("some error", 3)
        assert "3rd time" in g

    def test_ordinal_4th(self):
        g = _escalation_guidance("some error", 4)
        assert "4th time" in g

    # -- Edge cases --

    def test_empty_error(self):
        """Empty error should produce generic advice, not crash."""
        g = _escalation_guidance("", 2)
        assert "Re-read the error" in g

    def test_error_with_multiple_patterns(self):
        """When error contains both 'halted' phrase and 'sort mismatch',
        the first matching pattern (invoke) should win."""
        g = _escalation_guidance(
            "has no 'halted' branch AND sort mismatch detected", 2
        )
        # invoke pattern matches first
        assert "INVOKE REQUIRES" in g

    def test_escalation_includes_header(self):
        """Every escalation should start with the WARNING header."""
        for error in ["has no 'halted' branch", "sort mismatch", "Unexpected character",
                       "unknown type", "novel error"]:
            g = _escalation_guidance(error, 2)
            assert "WARNING" in g
            assert "SAME error" in g

    def test_high_repeat_count(self):
        """Repeat count of 5 should still produce valid output."""
        g = _escalation_guidance("sort mismatch", 5)
        assert "5th time" in g

    # -- Verification failure patterns --

    def test_verification_infeasible_guard(self):
        g = _escalation_guidance("guard is infeasible given path conditions", 2)
        assert "VERIFICATION FAILURE" in g

    def test_verification_unsatisfiable(self):
        g = _escalation_guidance("guard is unsatisfiable", 2)
        assert "VERIFICATION FAILURE" in g

    def test_verification_ensures(self):
        g = _escalation_guidance("ensures do not hold at accepting state", 2)
        assert "VERIFICATION FAILURE" in g

    def test_verification_does_not_false_trigger_on_invoke(self):
        """Invoke errors should NOT match verification pattern."""
        g = _escalation_guidance("has no 'halted' branch", 2)
        assert "VERIFICATION FAILURE" not in g


# ===========================================================================
# Retry loop state machine
# ===========================================================================

class TestRetryLoopStateMachine:
    """Test the consecutive_same_error tracking logic in isolation.

    Simulates the state machine from AgentLoop.make_plan without
    needing actual LLM calls or plan compilation.
    """

    @staticmethod
    def _simulate_loop(error_sequence: list[tuple[str, str]]) -> list[int]:
        """Simulate the retry loop error tracking.

        Parameters
        ----------
        error_sequence : list of (error_class, error_msg)
            Each entry is ("gen", msg) or ("verify", msg).

        Returns
        -------
        list of consecutive_same_error values after each iteration.
        """
        prev_error_sig = None
        consecutive_same_error = 0
        counts = []
        for error_class, error_msg in error_sequence:
            error_sig = f"{error_class}:" + _error_signature(error_msg)
            if error_sig == prev_error_sig:
                consecutive_same_error += 1
            else:
                consecutive_same_error = 1
                prev_error_sig = error_sig
            counts.append(consecutive_same_error)
        return counts

    def test_same_gen_error_increments(self):
        counts = self._simulate_loop([
            ("gen", "has no 'halted' branch at state 'a'"),
            ("gen", "has no 'halted' branch at state 'b'"),
            ("gen", "has no 'halted' branch at state 'c'"),
        ])
        assert counts == [1, 2, 3]

    def test_different_gen_errors_reset(self):
        counts = self._simulate_loop([
            ("gen", "has no 'halted' branch"),
            ("gen", "sort mismatch"),
            ("gen", "unknown type"),
        ])
        assert counts == [1, 1, 1]

    def test_gen_then_verify_resets(self):
        """Gen error followed by verify error should reset counter."""
        counts = self._simulate_loop([
            ("gen", "Type conflict at state 'foo'"),
            ("verify", "Type conflict at state 'foo'"),
        ])
        # Different prefixes, so counter resets
        assert counts == [1, 1]

    def test_alternating_errors_never_escalate(self):
        """Alternating between two errors should never reach 2."""
        counts = self._simulate_loop([
            ("gen", "error A"),
            ("gen", "error B"),
            ("gen", "error A"),
            ("gen", "error B"),
        ])
        assert all(c == 1 for c in counts)

    def test_escalation_triggers_at_2(self):
        counts = self._simulate_loop([
            ("gen", "same error"),
            ("gen", "same error"),
        ])
        assert counts[-1] == 2  # triggers escalation

    def test_different_error_breaks_streak(self):
        counts = self._simulate_loop([
            ("gen", "error A"),
            ("gen", "error A"),
            ("gen", "error B"),  # different
            ("gen", "error A"),
        ])
        assert counts == [1, 2, 1, 1]

    def test_missing_main_tracking(self):
        """MissingMain uses a fixed signature, should track repeats."""
        counts = self._simulate_loop([
            ("gen", "MissingMain"),
            ("gen", "MissingMain"),
            ("gen", "MissingMain"),
        ])
        assert counts == [1, 2, 3]

    def test_success_not_tracked(self):
        """A success between errors doesn't feed into the loop.
        In real code, success returns early. This just verifies
        the counter behavior for the error-only path."""
        counts = self._simulate_loop([
            ("gen", "error A"),
            # (success would return here in real code)
            ("gen", "error A"),  # no success entry, so this is next error
        ])
        assert counts == [1, 2]


# ===========================================================================
# Prompt loading and constants
# ===========================================================================

class TestPromptLoading:
    """Verify that prompt files are loaded and contain expected content."""

    def test_mistakes_summary_loaded(self):
        """Minimal summary should be loaded for base prompt."""
        assert len(MISTAKES_SUMMARY_PROMPT) > 0, "mistakes_summary.md not loaded"

    def test_mistakes_summary_has_quick_reference(self):
        """Summary should have the quick reference table."""
        assert "Quick Reference" in MISTAKES_SUMMARY_PROMPT

    def test_mistakes_summary_has_critical_rules(self):
        """Summary should have the critical rules section."""
        assert "Critical Rules" in MISTAKES_SUMMARY_PROMPT

    def test_category_specific_mistakes_loaded(self):
        """Category-specific mistake files should be loadable."""
        # Test that key categories return content
        guard_mistakes = get_relevant_mistakes("GuardFeasibility")
        assert len(guard_mistakes) > 0, "guard mistakes not loaded"

        precond_mistakes = get_relevant_mistakes("PreconditionFeasibility")
        assert len(precond_mistakes) > 0, "precondition mistakes not loaded"

    def test_error_guidance_has_fix_patterns(self):
        """Error guidance should have fix patterns."""
        guidance = get_error_guidance("GuardFeasibility", "test error")
        assert len(guidance.fix_patterns) > 0
        assert len(guidance.common_causes) > 0

    def test_format_error_feedback_includes_category(self):
        """Formatted error feedback should include the category."""
        feedback = format_error_feedback(
            spec="PreconditionFeasibility",
            message="Test error message",
            fix="Add x != '' to ensures",
        )
        assert "PreconditionFeasibility" in feedback
        assert "Test error message" in feedback

    def test_format_error_feedback_includes_plan_on_retry(self):
        """Formatted error feedback should include plan on retry attempts."""
        feedback = format_error_feedback(
            spec="GuardFeasibility",
            message="Test error",
            plan_str="plan main { inputs {} start { goto done } accepting done }",
            attempt=2,
        )
        assert "plan main" in feedback
        assert "Current Plan" in feedback or "Your Current Plan" in feedback

    def test_format_error_feedback_escalates_on_multiple_attempts(self):
        """Formatted error feedback should escalate on multiple failed attempts."""
        feedback = format_error_feedback(
            spec="GuardFeasibility",
            message="Test error",
            attempt=3,
        )
        assert "Multiple Attempts" in feedback or "attempt 3" in feedback.lower()

    def test_plan_format_loaded(self):
        assert len(PLAN_DSL_FORMAT_PROMPT) > 0, "planner DSL format prompt not loaded"

    def test_plan_format_invoke_required_callout(self):
        """Invoke section should have the halted branch requirement callout."""
        # DSL format uses invoke with accepted/halted branches
        assert "halted" in PLAN_DSL_FORMAT_PROMPT and "branch" in PLAN_DSL_FORMAT_PROMPT

    def test_max_history_entries_is_positive(self):
        assert _MAX_HISTORY_ENTRIES >= 1


# ===========================================================================
# Planner history capping
# ===========================================================================

class TestHistoryCapping:
    """Verify that planner history is properly capped."""

    def test_history_cap_prevents_unbounded_growth(self):
        """Simulate the history append + cap logic.

        Uses in-place deletion (not reassignment) because dspy.History
        is a frozen Pydantic model.
        """
        import dspy
        prev_turns = dspy.History(messages=[])

        # Simulate 10 retries
        for i in range(10):
            verifier_msg = f"Error on attempt {i}"
            error_summary = verifier_msg[:300]
            prev_turns.messages.append({
                "prior_error_summary": error_summary,
                "response": f"I will fix attempt {i}",
            })
            # Mirror the actual planner code: in-place deletion
            while len(prev_turns.messages) > _MAX_HISTORY_ENTRIES:
                del prev_turns.messages[0]

        assert len(prev_turns.messages) == _MAX_HISTORY_ENTRIES
        # Should contain only the last entry
        assert "attempt 9" in prev_turns.messages[-1]["prior_error_summary"]

    def test_first_attempt_does_not_store_history(self):
        """Empty verifier_msg (first attempt) should not add to history."""
        import dspy
        prev_turns = dspy.History(messages=[])

        verifier_msg = ""  # first attempt
        # The planner code checks `if verifier_msg:` before appending
        if verifier_msg:
            prev_turns.messages.append({"prior_error_summary": "", "response": "ok"})

        assert len(prev_turns.messages) == 0

    def test_history_entry_excludes_plan_json(self):
        """History entries should not contain plan_json to save tokens."""
        import dspy
        prev_turns = dspy.History(messages=[])

        # Simulate what the planner does
        verifier_msg = "Some error"
        error_summary = verifier_msg[:300]
        entry = {
            "prior_error_summary": error_summary,
            "response": "I will fix this",
        }
        prev_turns.messages.append(entry)

        assert "plan_json" not in entry
        assert "prior_error_summary" in entry
        assert "response" in entry

    def test_error_summary_truncation(self):
        """Long verifier_msg should be truncated to 300 chars in history."""
        long_msg = "x" * 500
        error_summary = long_msg[:300] + ("..." if len(long_msg) > 300 else "")
        assert len(error_summary) == 303  # 300 + "..."
        assert error_summary.endswith("...")

    def test_short_error_not_truncated(self):
        """Short verifier_msg should not get '...' appended."""
        short_msg = "Short error"
        error_summary = short_msg[:300] + ("..." if len(short_msg) > 300 else "")
        assert error_summary == "Short error"
        assert not error_summary.endswith("...")
