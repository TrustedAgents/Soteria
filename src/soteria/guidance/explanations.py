"""Why a tracked plan stopped, in the words of the plan's author."""

from soteria.language.expressions import Literal, evaluate
from soteria.language.plans import ChoiceMode
from soteria.language.printing import atoms, expression_text
from soteria.language.values import freeze


def _decides(state, transition) -> bool:
    """Whether leaving ``state`` by ``transition`` depended on a test."""
    always = isinstance(transition.guard, Literal) and transition.guard.value is True
    return len(state.transitions) > 1 or not always


def halt_reason(machine, compiled, configuration):
    """The last test on a halted path that sent it to the halt, or None.

    The record names the plan and line of the test and gives each condition as
    written, with the value it had and the values of the tests it is made of. A
    path that reaches its halt with no test since its last call has no such
    reason. Values are those at the halt; only pure steps lie between the test
    and the halt, so they are the values the test saw unless an update on the
    way changed one.
    """
    sources = {
        transition.id: state for state in machine.plan.states for transition in state.transitions
    }
    for step in reversed(configuration.path):
        state = sources[step.transition]
        position = next(
            index for index, item in enumerate(state.transitions) if item.id == step.transition
        )
        taken = state.transitions[position]
        if not _decides(state, taken):
            if taken.action is not None:
                return None  # Straight from a call to the halt.
            continue
        origin = next((item for item in compiled.origins if item.state == state.id), None)
        scope = next(
            (
                item
                for item in compiled.scopes
                if origin is not None
                and item.plan == origin.plan
                and item.invocation == origin.invocation
            ),
            None,
        )
        names = {} if scope is None else {target: name for name, target in scope.variables}

        def described(guard, expected):
            parts = {}
            # A condition that is one test is its own account.
            for part in atoms(guard) if len(atoms(guard)) > 1 else ():
                value = evaluate(part, configuration.bindings, machine.schema)
                if value.known and type(value.value) is bool:
                    parts[expression_text(part, names)] = value.value
            return {"condition": expression_text(guard, names), "was": expected, "tests": parts}

        ordered = state.mode != ChoiceMode.NONDETERMINISTIC
        conditions = [
            described(item.guard, False)
            for item in (state.transitions[:position] if ordered else ())
            if not (isinstance(item.guard, Literal) and item.guard.value is True)
        ]
        if not (isinstance(taken.guard, Literal) and taken.guard.value is True):
            conditions.append(described(taken.guard, True))
        if not conditions:
            return None
        reason = {"conditions": conditions}
        if origin is not None:
            reason["plan"] = origin.plan
            if "line" in origin.span:
                reason["line"] = origin.span["line"]
        return freeze(reason)
    return None


def halt_sentence(reason) -> str:
    """One sentence for a check message."""
    where = ""
    if "plan" in reason:
        where = f" in {reason['plan']}" + (f", line {reason['line']}" if "line" in reason else "")
    parts = []
    for item in reason["conditions"]:
        tests = ", ".join(f"{text} is {str(value).lower()}" for text, value in item["tests"].items())
        parts.append(
            f"`{item['condition']}` was {str(item['was']).lower()}" + (f" ({tests})" if tests else "")
        )
    return f"It stopped{where} because " + "; and ".join(parts)
