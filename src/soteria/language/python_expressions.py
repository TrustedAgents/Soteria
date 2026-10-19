"""Translate a closed Python expression fragment directly to typed IR."""

import ast

from soteria.language.expressions import (
    Field,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Record,
    Variable,
    infer_type,
    literal,
)
from soteria.language.types import RecordType, SequenceType


class PlanSyntaxError(ValueError):
    def __init__(self, message, node=None):
        self.line = getattr(node, "lineno", 1) or 1
        self.column = getattr(node, "col_offset", (getattr(node, "offset", 1) or 1) - 1) + 1
        super().__init__(f"{self.line}:{self.column}: {message}")


def parse_syntax(source, mode="exec", *, max_characters=100000, max_nodes=10000):
    if type(source) is not str or len(source) > max_characters:
        raise PlanSyntaxError("Source must be text within the parser size limit")
    try:
        tree = ast.parse(source, mode=mode)
    except (SyntaxError, RecursionError) as exc:
        raise PlanSyntaxError(f"Invalid Python syntax: {exc}", exc) from exc
    if sum(1 for _ in ast.walk(tree)) > max_nodes:
        raise PlanSyntaxError("Syntax tree exceeds the parser node limit")
    return tree


def expression(node, expected=None):
    """Construct only language expressions; never evaluate Python code."""
    if isinstance(node, ast.Constant):
        try:
            return literal(node.value, expected)
        except (TypeError, ValueError) as exc:
            raise PlanSyntaxError(str(exc), node) from exc
    if isinstance(node, ast.Name):
        return Variable(node.id)
    if isinstance(node, ast.Attribute):
        return Field(expression(node.value), node.attr)
    if isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Constant) and type(node.slice.value) is str:
            return Field(expression(node.value), node.slice.value)
        return Operation(Operator.AT, (expression(node.value), expression(node.slice)))
    if isinstance(node, (ast.List, ast.Tuple)):
        if not node.elts:
            if not isinstance(expected, SequenceType):
                raise PlanSyntaxError("Empty sequences require a declared sequence type", node)
            return literal((), expected)
        element = expected.element if isinstance(expected, SequenceType) else None
        items = [Operation(Operator.SINGLETON, (expression(item, element),)) for item in node.elts]
        result = items[0]
        for item in items[1:]:
            result = Operation(Operator.CONCAT, (result, item))
        return result
    if isinstance(node, ast.Dict):
        fields = dict(expected.fields) if isinstance(expected, RecordType) else {}
        if any(
            not isinstance(key, ast.Constant) or type(key.value) is not str for key in node.keys
        ):
            raise PlanSyntaxError(
                "Records require constant string keys; unpacking is unsupported", node
            )
        return Record(
            tuple(
                (key.value, expression(value, fields.get(key.value)))
                for key, value in zip(node.keys, node.values, strict=True)
            )
        )
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            return Operation(Operator.NOT, (expression(node.operand),))
        if isinstance(node.op, ast.USub):
            return Operation(Operator.SUB, (literal(0), expression(node.operand)))
    if isinstance(node, ast.BinOp):
        operator = {ast.Add: Operator.ADD, ast.Sub: Operator.SUB, ast.Mult: Operator.MUL}.get(
            type(node.op)
        )
        if operator:
            return Operation(operator, (expression(node.left), expression(node.right)))
    if isinstance(node, ast.BoolOp):
        operator = Operator.AND if isinstance(node.op, ast.And) else Operator.OR
        values = [expression(value) for value in node.values]
        result = values[0]
        for value in values[1:]:
            result = Operation(operator, (result, value))
        return result
    if isinstance(node, ast.Compare):
        operators = {
            ast.Eq: Operator.EQ,
            ast.NotEq: Operator.NE,
            ast.Lt: Operator.LT,
            ast.LtE: Operator.LE,
            ast.Gt: Operator.GT,
            ast.GtE: Operator.GE,
        }
        operands = [node.left, *node.comparators]
        conditions = []
        for index, comparison in enumerate(node.ops):
            if type(comparison) not in operators:
                raise PlanSyntaxError("Unsupported comparison operator", node)
            conditions.append(
                Operation(
                    operators[type(comparison)],
                    (expression(operands[index]), expression(operands[index + 1])),
                )
            )
        result = conditions[0]
        for condition in conditions[1:]:
            result = Operation(Operator.AND, (result, condition))
        return result
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if (
            node.func.id in ("all", "any")
            and len(node.args) == 1
            and isinstance(node.args[0], ast.GeneratorExp)
        ):
            generator = node.args[0]
            if len(generator.generators) != 1:
                raise PlanSyntaxError("Quantifiers require one finite source", node)
            binding = generator.generators[0]
            if not isinstance(binding.target, ast.Name) or binding.ifs or binding.is_async:
                raise PlanSyntaxError(
                    "Quantifier filters, unpacking, and async iteration are unsupported", node
                )
            return Quantifier(
                QuantifierKind.ALL if node.func.id == "all" else QuantifierKind.ANY,
                binding.target.id,
                expression(binding.iter),
                expression(generator.elt),
            )
        operator = {
            "len": Operator.LENGTH,
            "singleton": Operator.SINGLETON,
            "concat": Operator.CONCAT,
        }.get(node.func.id)
        if operator and len(node.args) == (2 if operator == Operator.CONCAT else 1):
            return Operation(operator, tuple(expression(arg) for arg in node.args))
    raise PlanSyntaxError(f"Unsupported expression: {type(node).__name__}", node)


def parse_expression(source, schema, *, expected=None):
    tree = parse_syntax(source, "eval")
    try:
        result = expression(tree.body, expected)
        actual = infer_type(result, schema)
        if expected is not None and actual != expected:
            raise TypeError(f"Expected {expected!r}; got {actual!r}")
        return result
    except (TypeError, ValueError, RecursionError) as exc:
        if isinstance(exc, PlanSyntaxError):
            raise
        raise PlanSyntaxError(str(exc), tree.body) from exc
