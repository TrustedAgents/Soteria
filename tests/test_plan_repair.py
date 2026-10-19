from dataclasses import replace

import pytest
from test_machine import contact_plan

from soteria.language.expressions import literal
from soteria.language.plan_encoding import plan_data
from soteria.language.plans import State, Terminal
from soteria.language.values import fingerprint
from soteria.planning import PlanPatch


def test_patch_keeps_unaffected_structure_and_cannot_apply_to_a_stale_base():
    plan = contact_plan()
    state = plan.states[0]
    repaired = replace(
        state, transitions=tuple(replace(edge, guard=literal(False)) for edge in state.transitions)
    )
    patch = PlanPatch(fingerprint(plan_data(plan)), (repaired,))
    result = patch.apply(plan)
    assert result.states[0] == repaired
    assert result.states[1] is plan.states[1]
    assert plan.states[0] == state and result.parameters == plan.parameters
    with pytest.raises(ValueError, match="different plan revision"):
        patch.apply(result)


def test_patch_cannot_silently_insert_states_or_duplicate_replacements():
    plan = contact_plan()
    with pytest.raises(ValueError, match="existing states"):
        PlanPatch(fingerprint(plan_data(plan)), (State("new", terminal=Terminal.ACCEPT),)).apply(
            plan
        )
    with pytest.raises(ValueError, match="Duplicate"):
        PlanPatch(fingerprint(plan_data(plan)), (plan.states[0], plan.states[0]))
