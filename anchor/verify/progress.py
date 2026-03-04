import z3

from anchor.plan.plan import Plan


def structurally_reach(plan: Plan):
    """Every reachable state from the initial state can reach an accepting state"""

    reachability_map = {}

    def get_reachable_states(plan: Plan, src: str, visited: set[str]) -> set[str]:
        if src in visited:
            return set()
        if src in reachability_map:
            return reachability_map[src]
        visited.add(src)
        reachable = {src}
        for t in plan.transitions_from(src):
            reachable |= get_reachable_states(plan, t.dst, visited)
            reachability_map[src] |= reachability_map[t.dst]
        return reachable

    reachable_from_init = set()

    for label in plan.initial_states:
        reachable_from_init |= get_reachable_states(plan, label, set())

    for label in reachable_from_init:
        if not plan.accepting.intersection(reachability_map.get(label, set())):
            return False
    return True

def guard_feasible(plan: Plan):
    """There must be at least one transition whose guard is satisfiable"""
    return False
