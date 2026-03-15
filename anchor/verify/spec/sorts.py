import z3
import functools
from anchor.utils import solve_for_value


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
                      ("constraints", Constraints),
                      ("transitions", Transitions))
SNode = SNode.create()

# Variable is used at CNode
Use = z3.Function("Use", z3.IntSort(), z3.IntSort(), z3.BoolSort())
# Variable is defined by CNode
Define = z3.Function("Define", z3.IntSort(), z3.IntSort(), z3.BoolSort())
# Data from v1 flows to v2 through a transition
Flow = z3.Function("Flow", z3.IntSort(), z3.IntSort(), z3.IntSort(), z3.BoolSort())
# There is a flow path from v1 to v2
Path = z3.Function("Path", z3.IntSort(), z3.IntSort(), z3.BoolSort())
# Check if a transition performs certain action
IsAction = z3.Function("IsAction", z3.IntSort(), z3.StringSort(), z3.BoolSort())

def check_sort(sort: z3.DatatypeSortRef):
        def decorator(func):
            @functools.wraps(func)
            def wrapper(v: z3.DatatypeRef):
                if v.sort() != sort:
                    raise TypeError(f"Expected {sort.name()}, got {v.sort().name()}")
                return func(v)
            return wrapper
        return decorator

class Accessors:
    class Variable:
        @staticmethod
        @check_sort(Variable)
        def id(v: z3.DatatypeRef) -> int:
            return solve_for_value(Variable.accessor(0, 0)(v)).as_string()

        @staticmethod
        @check_sort(Variable)
        def at_state(v: z3.DatatypeRef) -> int:
            return solve_for_value(Variable.accessor(0, 1)(v)).as_string()

        @staticmethod
        @check_sort(Variable)
        def name(v: z3.DatatypeRef) -> str:
            return solve_for_value(Variable.accessor(0, 2)(v)).as_string()

        @staticmethod
        @check_sort(Variable)
        def constraint(v: z3.DatatypeRef) -> z3.BoolRef:
            return Variable.accessor(0, 3)(v)

    class CNode:
        @staticmethod
        @check_sort(CNode)
        def id(v: z3.DatatypeRef) -> int:
            return solve_for_value(CNode.accessor(0, 0)(v)).as_long()

        @staticmethod
        @check_sort(CNode)
        def src(v: z3.DatatypeRef) -> int:
            return solve_for_value(CNode.accessor(0, 1)(v)).as_long()

        @staticmethod
        @check_sort(CNode)
        def action(v: z3.DatatypeRef) -> str:
            return solve_for_value(CNode.accessor(0, 2)(v)).as_string()

        @staticmethod
        @check_sort(CNode)
        def variables(v: z3.DatatypeRef) -> z3.ExprRef:
            return CNode.accessor(0, 3)(v)

        @staticmethod
        @check_sort(CNode)
        def guard(v: z3.DatatypeRef) -> z3.BoolRef:
            return CNode.accessor(0, 4)(v)

        @staticmethod
        @check_sort(CNode)
        def dst(v: z3.DatatypeRef) -> int:
            return solve_for_value(CNode.accessor(0, 5)(v)).as_long()

    class SNode:
        @staticmethod
        @check_sort(SNode)
        def id(v: z3.DatatypeRef) -> int:
            return solve_for_value(SNode.accessor(0, 0)(v)).as_long()

        @staticmethod
        @check_sort(SNode)
        def label(v: z3.DatatypeRef) -> str:
            return solve_for_value(SNode.accessor(0, 1)(v)).as_string()

        @staticmethod
        @check_sort(SNode)
        def path_condition(v: z3.DatatypeRef) -> z3.BoolRef:
            return SNode.accessor(0, 2)(v)

        @staticmethod
        @check_sort(SNode)
        def constraints(v: z3.DatatypeRef) -> z3.ExprRef:
            return SNode.accessor(0, 3)(v)

        @staticmethod
        @check_sort(SNode)
        def transitions(v: z3.DatatypeRef) -> z3.ExprRef:
            return SNode.accessor(0, 4)(v)
        
__all__ = ["Variable", "Constraints", "CNode", "Transitions", "SNode", "Use", "Define", "Flow", "Path", "IsAction", "Accessors"]