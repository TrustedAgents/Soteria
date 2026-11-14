"""Ghost recipes for exact result-field origins and allowed scalar operations."""

from soteria.guidance.witnesses import available_expression
from soteria.language.expressions import (
    Field,
    Literal,
    Operation,
    Operator,
    Record,
    Variable,
    dependencies,
)
from soteria.language.types import Primitive

DECLARATIONS = """
datatype OriginPart = OriginKey(key: string) | OriginIndex(index: int)
datatype ValueLineage = NoLineage | ResultLineage(occurrence: int, tool: int, resultPath: seq<OriginPart>) | ProjectLineage(base: ValueLineage, selector: OriginPart) | ScalarLineage(operator: int, lhs: ValueLineage, rhs: ValueLineage) | RecordLineage(fields: map<OriginPart, ValueLineage>) | UnknownLineage
function {:fuel 32} HasOrigin(value: ValueLineage, path: seq<OriginPart>, tool: int, sourcePath: seq<OriginPart>, allowed: set<int>): bool
  decreases value
{
  match value
  case NoLineage => false
  case UnknownLineage => false
  case ResultLineage(occurrence, sourceTool, resultPath) => sourceTool == tool && resultPath + path == sourcePath
  case ProjectLineage(base, selector) => HasOrigin(base, [selector] + path, tool, sourcePath, allowed)
  case ScalarLineage(operator, lhs, rhs) => |path| == 0 && operator in allowed && (HasOrigin(lhs, [], tool, sourcePath, allowed) || HasOrigin(rhs, [], tool, sourcePath, allowed))
  case RecordLineage(fields) => if |path| == 0 then (exists field :: field in fields && HasOrigin(fields[field], [], tool, sourcePath, allowed)) else path[0] in fields && HasOrigin(fields[path[0]], path[1..], tool, sourcePath, allowed)
}
"""


class LineageEncoder:
    def __init__(self, plan_encoder):
        self.plan = plan_encoder
        self.tools = {tool: index for index, tool in enumerate(sorted(plan_encoder.tools))}
        self.operators = {op: index for index, op in enumerate(Operator)}
        self.names = {
            name: f"lineage{index}"
            for index, (name, _) in enumerate(plan_encoder.plan.variables.fields)
        }

    def part(self, value):
        return (
            f"OriginKey({self.plan.encoder.value(value, Primitive.STRING)})"
            if type(value) is str
            else f"OriginIndex({value})"
        )

    def path(self, path):
        return "[" + ", ".join(self.part(value) for value in path) + "]"

    def source(self, occurrence, tool):
        return f"ResultLineage({occurrence}, {self.tools[tool]}, [])"

    def expression(self, expr):
        expr = available_expression(expr, {}, self.plan.schema)
        if not dependencies(expr):
            return "NoLineage"
        if isinstance(expr, Variable):
            return self.names.get(expr.name, "NoLineage")
        if isinstance(expr, Field):
            return f"ProjectLineage({self.expression(expr.record)}, {self.part(expr.name)})"
        if isinstance(expr, Record):
            fields = ", ".join(
                f"{self.part(name)} := {self.expression(value)}" for name, value in expr.fields
            )
            return f"RecordLineage(map[{fields}])"
        if isinstance(expr, Operation):
            op = expr.operator
            if op == Operator.AT:
                index = expr.operands[1]
                if isinstance(index, Literal) and type(index.value) is int and index.value >= 0:
                    return f"ProjectLineage({self.expression(expr.operands[0])}, {self.part(index.value)})"
                return "UnknownLineage"
            if op in (Operator.SINGLETON, Operator.CONCAT):
                return "UnknownLineage"
            parts = [self.expression(value) for value in expr.operands]
            if len(parts) == 1:
                parts.append("NoLineage")
            normal = f"ScalarLineage({self.operators[op]}, {parts[0]}, {parts[1]})"
            if op in (Operator.AND, Operator.OR):
                decisive = op == Operator.OR
                if any(
                    isinstance(value, Literal) and value.value is decisive
                    for value in expr.operands
                ):
                    return "NoLineage"
                encoded = [
                    self.plan.encoder.encode(
                        value,
                        self.plan.schema,
                        self.plan.names,
                        availability=self.plan.availability,
                    )
                    for value in expr.operands
                ]
                for i in (1, 0):
                    known = encoded[i]
                    other = encoded[1 - i]
                    reduced = f"ScalarLineage({self.operators[op]}, {parts[i]}, NoLineage)"
                    value = known.text if decisive else f"!({known.text})"
                    normal = f"(if ({known.available}) && ({value}) && !({other.available}) then {reduced} else {normal})"
            return normal
        return "UnknownLineage"

    def supported(self, expr, unavailable, path=()):
        expr = available_expression(expr, {}, self.plan.schema)
        if not dependencies(expr):
            return True
        if isinstance(expr, Variable):
            return expr.name not in unavailable
        if isinstance(expr, Field):
            return self.supported(expr.record, unavailable, (expr.name,) + path)
        if isinstance(expr, Record):
            if path:
                return self.supported(dict(expr.fields)[path[0]], unavailable, path[1:])
            return all(self.supported(value, unavailable) for _, value in expr.fields)
        if isinstance(expr, Operation):
            if expr.operator == Operator.AT:
                index = expr.operands[1]
                return (
                    isinstance(index, Literal)
                    and type(index.value) is int
                    and index.value >= 0
                    and self.supported(expr.operands[0], unavailable, (index.value,) + path)
                )
            if path or expr.operator in (Operator.SINGLETON, Operator.CONCAT):
                return False
            return all(self.supported(value, unavailable) for value in expr.operands)
        return False

    def requirement(self, expression, requirement):
        allowed = (
            "{" + ", ".join(str(self.operators[op]) for op in requirement.transformations) + "}"
        )
        return f"HasOrigin({expression}, {self.path(requirement.argument_path)}, {self.tools[requirement.source_tool]}, {self.path(requirement.result_path)}, {allowed})"
