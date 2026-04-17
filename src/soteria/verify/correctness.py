from typing import Callable

import z3

from .language.core import *


Action = str | Callable

def _extract_action_name(action: Action):
    if isinstance(action, str):
        return action
    elif callable(action):
        return action.__name__
    else:
        raise ValueError(f"Unsupported action type: {type(action)}")


def call_pattern(actions: list[Action], check_exists=False) -> Spec:
    """Matches a sequence of calls with the given action names, in order."""
    if not actions:
        raise ValueError("actions list cannot be empty")
    if len(actions) == 1:
        raise ValueError("call_pattern requires at least 2 actions to specify a sequence")

    quantifiers = [call(f"c{i}", _extract_action_name(actions[i])) for i in range(len(actions))]
    pattern = ForAll(quantifiers, body=And(
        *[happens_before(
            quantifiers[i], quantifiers[i+1]
        ) for i in range(len(quantifiers) - 1)]
    ), fix="Ensure actions occur in the specified order.")
    if check_exists:
        pattern = And(pattern, Exists(quantifiers, body=And(
            *[happens_before(
                quantifiers[i], quantifiers[i+1]
            ) for i in range(len(quantifiers) - 1)]
        ), fix="Ensure the action sequence exists in the plan."))
    return pattern

def happens_before_if(before: Action, after: Action, predicate: Callable[[QCall, QCall], Spec]) -> Spec:
    """Matches happens-before between calls to before and after if the predicate holds."""
    c_before = call("c_before", _extract_action_name(before))
    c_after = call("c_after", _extract_action_name(after))
    return ForAll([c_before, c_after], body=Implies(
        predicate(c_before, c_after),
        happens_before(c_before, c_after)
    ), fix=f"Ensure '{_extract_action_name(before)}' happens before '{_extract_action_name(after)}' when the predicate holds.")

def happens_before_iff(before: Action, after: Action, predicate: Callable[[QCall, QCall], Spec]) -> Spec:
    """Matches happens-before between calls to before and after if and only if the predicate holds."""
    c_before = call("c_before", _extract_action_name(before))
    c_after = call("c_after", _extract_action_name(after))
    return ForAll([c_before, c_after], body=And(
        Implies(predicate(c_before, c_after), happens_before(c_before, c_after)),
        Implies(happens_before(c_before, c_after), predicate(c_before, c_after))
    ), fix=f"Ensure '{_extract_action_name(before)}' happens before '{_extract_action_name(after)}' iff the predicate holds.")

def output_consumed(producer: Action, consumer: Action) -> Spec:
    v = var("consumer_input", z3.StringSort())
    p_call = call("producer_call", _extract_action_name(producer))
    c_call = call("consumer_call", _extract_action_name(consumer))
    cond = IsInputOf(v, c_call)
    return ForAll([p_call],
                  body=Exists([c_call, v],
                              body=And(cond, value_flows(output_of(p_call), v)),
                              fix=f"Ensure output of '{_extract_action_name(producer)}' is consumed by '{_extract_action_name(consumer)}'."),
                  fix=f"Ensure every '{_extract_action_name(producer)}' output is consumed by a '{_extract_action_name(consumer)}' call.")

def happened_at_halt(*actions: Action) -> Spec:
    s = QState("s")
    action_names = ", ".join(_extract_action_name(a) for a in actions)
    return ForAll(
        s, body=Implies(
            is_terminating_state(s),
            And(*[has_happened(call(f"c_{i}", _extract_action_name(action)), s)
                  for i, action in enumerate(actions)])
        ),
        fix=f"Ensure actions [{action_names}] have happened before any halting state.")

def happened_at_success(*actions: Action) -> Spec:
    s = QState("s")
    action_names = ", ".join(_extract_action_name(a) for a in actions)
    return ForAll(
        s, body=Implies(
            is_accepting_state(s),
            And(*[has_happened(call(f"c_{i}", _extract_action_name(action)), s)
                  for i, action in enumerate(actions)])
        ),
        fix=f"Ensure actions [{action_names}] have happened before any accepting state.")
