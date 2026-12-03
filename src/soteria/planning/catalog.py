"""Small reusable-plan interfaces with explicit expansion references."""

from soteria.language.plan_encoding import plan_data
from soteria.language.plans import ForEach, Invoke
from soteria.language.values import freeze


def plan_interface(plan):
    data = plan_data(plan)
    return freeze(
        {
            **{
                key: data[key]
                for key in (
                    "id",
                    "version",
                    "parameters",
                    "result",
                    "requires",
                    "ensures",
                    "effect",
                )
                if key in data
            },
            "dependencies": tuple(
                sorted(
                    {
                        edge.action.plan
                        for state in plan.states
                        for edge in state.transitions
                        if isinstance(edge.action, (Invoke, ForEach))
                    }
                )
            ),
            "body_ref": f"plan:{plan.id}",
        }
    )


def planning_catalog(snapshot, task_type):
    plans = {plan.id: plan for plan in snapshot.plans}
    relevant = set(snapshot.task(task_type).relevant_plans)
    selected = set()
    pending = list(relevant)
    while pending:
        identifier = pending.pop()
        if identifier in selected:
            continue
        selected.add(identifier)
        pending.extend(plan_interface(plans[identifier])["dependencies"])
    return freeze(
        tuple(
            {**plan_interface(plans[identifier]), "recommended": identifier in relevant}
            for identifier in sorted(selected)
        )
    )
