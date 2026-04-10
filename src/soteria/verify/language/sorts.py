import z3
import functools
from soteria.utils.compile import solve_for_value


Variable = z3.Datatype("Variable")
Variable.declare("make", ("id", z3.IntSort()), ("at_state", z3.IntSort()),
                         ("name", z3.StringSort()), ("constraint", z3.BoolSort()))
Variable = Variable.create()

Constraints = z3.SeqSort(Variable)

CNode = z3.Datatype("Transitions")
CNode.declare("make", ("id", z3.IntSort()),
                      ("src", z3.IntSort()), ("action", z3.StringSort()), ("variables", Constraints),
                      ("guard", z3.BoolSort()), ("dst", z3.IntSort()))
CNode = CNode.create()
Transitions = z3.SeqSort(CNode)

SNode = z3.Datatype("StateNode")
SNode.declare("make", ("id", z3.IntSort()), ("label", z3.StringSort()),
                      ("path_condition", z3.BoolSort()),
                      ("constraints", Constraints))
SNode = SNode.create()

# Variable is used at CNode
Use = z3.Function("Use", z3.IntSort(), z3.IntSort(), z3.BoolSort())
# Variable is defined by CNode
Define = z3.Function("Define", z3.IntSort(), z3.IntSort(), z3.BoolSort())
# Data from v1 flows to v2 through a transition
Flow = z3.Function("Flow", z3.IntSort(), z3.IntSort(), z3.IntSort(), z3.BoolSort())
# There is a data-flow path from v1 to v2
FlowPath = z3.Function("FlowPath", z3.IntSort(), z3.IntSort(), z3.BoolSort())
# Check if a transition performs certain action
IsAction = z3.Function("IsAction", z3.IntSort(), z3.StringSort(), z3.BoolSort())

# --- Execution / happens-before relations ---
# Transition edge from state s1 to s2 via action a
Edge = z3.Function("Edge", z3.IntSort(), z3.IntSort(), z3.IntSort(), z3.BoolSort())
# Forward edge (non-back-edge in DFS from initial states)
ForwardEdge = z3.Function("ForwardEdge", z3.IntSort(), z3.IntSort(), z3.IntSort(), z3.BoolSort())
# Back edge (closes a cycle in DFS from initial states)
BackEdge = z3.Function("BackEdge", z3.IntSort(), z3.IntSort(), z3.IntSort(), z3.BoolSort())
# Execution path: transitive closure of Edge (state-to-state reachability)
Path = z3.Function("Path", z3.IntSort(), z3.IntSort(), z3.BoolSort())
# Happened(s, a, d): action a has occurred before reaching state s.
# d=0: derivable via forward edges only (acyclic witness)
# d=1: derivation requires a back-edge (cyclic witness)
Happened = z3.Function("Happened", z3.IntSort(), z3.IntSort(), z3.IntSort(), z3.BoolSort())

NoReach = z3.Function("NoReach", z3.IntSort(), z3.IntSort(), z3.BoolSort())

def check_sort(sort: z3.DatatypeSortRef, eval_func=lambda x: x):
        def decorator(func):
            @functools.wraps(func)
            def wrapper(v: z3.DatatypeRef, **kwargs):
                if v.sort() != sort:
                    raise TypeError(f"Expected {sort.name()}, got {v.sort().name()}")
                return eval_func(func(v)) if 'raw' not in kwargs else func(v)
            return wrapper
        return decorator

def _to_int(expr):
    return solve_for_value(expr).as_long()

def _to_str(expr):
    return solve_for_value(expr).as_string()

class Accessors:
    class Variable:
        @staticmethod
        @check_sort(Variable, _to_int)
        def id(v: z3.DatatypeRef, **kwargs) -> int:
            return Variable.accessor(0, 0)(v)

        @staticmethod
        @check_sort(Variable, _to_int)
        def at_state(v: z3.DatatypeRef, **kwargs) -> int:
            return Variable.accessor(0, 1)(v)

        @staticmethod
        @check_sort(Variable, _to_str)
        def name(v: z3.DatatypeRef, **kwargs) -> str:
            return Variable.accessor(0, 2)(v)

        @staticmethod
        @check_sort(Variable)
        def constraint(v: z3.DatatypeRef, **kwargs) -> z3.BoolRef:
            return Variable.accessor(0, 3)(v)

    class CNode:
        @staticmethod
        @check_sort(CNode, _to_int)
        def id(v: z3.DatatypeRef, **kwargs) -> int:
            return CNode.accessor(0, 0)(v)

        @staticmethod
        @check_sort(CNode, _to_int)
        def src(v: z3.DatatypeRef, **kwargs) -> int:
            return CNode.accessor(0, 1)(v)

        @staticmethod
        @check_sort(CNode, _to_str)
        def action(v: z3.DatatypeRef, **kwargs) -> str:
            return CNode.accessor(0, 2)(v)

        @staticmethod
        @check_sort(CNode)
        def variables(v: z3.DatatypeRef, **kwargs) -> z3.ExprRef:
            return CNode.accessor(0, 3)(v)

        @staticmethod
        @check_sort(CNode)
        def guard(v: z3.DatatypeRef, **kwargs) -> z3.BoolRef:
            return CNode.accessor(0, 4)(v)

        @staticmethod
        @check_sort(CNode, _to_int)
        def dst(v: z3.DatatypeRef, **kwargs) -> int:
            return CNode.accessor(0, 5)(v)

    class SNode:
        @staticmethod
        @check_sort(SNode, _to_int)
        def id(v: z3.DatatypeRef, **kwargs) -> int:
            return SNode.accessor(0, 0)(v)

        @staticmethod
        @check_sort(SNode, _to_str)
        def label(v: z3.DatatypeRef, **kwargs) -> str:
            return SNode.accessor(0, 1)(v)

        @staticmethod
        @check_sort(SNode)
        def path_condition(v: z3.DatatypeRef, **kwargs) -> z3.BoolRef:
            return SNode.accessor(0, 2)(v)

        @staticmethod
        @check_sort(SNode)
        def constraints(v: z3.DatatypeRef, **kwargs) -> z3.ExprRef:
            return SNode.accessor(0, 3)(v)

        @staticmethod
        @check_sort(SNode)
        def transitions(v: z3.DatatypeRef, **kwargs) -> z3.ExprRef:
            return SNode.accessor(0, 4)(v)
        
__all__ = ["Variable", "Constraints", "CNode", "Transitions", "SNode",
           "Use", "Define", "Flow", "FlowPath", "IsAction",
           "Edge", "ForwardEdge", "BackEdge", "Path", "Happened",
           "Accessors", "NoReach"]