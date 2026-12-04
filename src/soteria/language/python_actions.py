"""Authoring syntax for declared types and tool, plan, and decision actions."""

import ast

from soteria.language.plans import Binding, Call, Decide, ForEach, Invoke
from soteria.language.python_expressions import PlanSyntaxError, expression
from soteria.language.types import Primitive, SequenceType, require_type


def annotation(node, types):
    if node is None or (isinstance(node, ast.Constant) and node.value is None):
        return Primitive.UNIT
    if isinstance(node, ast.Name):
        typ = {"int": Primitive.INT, "bool": Primitive.BOOL, "str": Primitive.STRING}.get(
            node.id, types.get(node.id)
        )
        if typ is not None:
            require_type(typ)
            return typ
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "list"
    ):
        return SequenceType(annotation(node.slice, types))
    raise PlanSyntaxError("Use a primitive, list[T], or a host-declared type name", node)


def _constant(node, typ):
    if not isinstance(node, ast.Constant) or type(node.value) is not typ:
        raise PlanSyntaxError(f"Expected a constant {typ.__name__}", node)
    return node.value


def _record_arguments(node, parameters):
    if not isinstance(node, ast.Dict):
        raise PlanSyntaxError("Arguments must be a record expression", node)
    return tuple(
        Binding(_constant(key, str), expression(value, parameters.get(_constant(key, str))))
        for key, value in zip(node.keys, node.values, strict=True)
    )


def action(node, *, tools, plans, decisions, bind=None):
    """Return an action and result type, or None for an ordinary expression."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return None
    kind = node.func.id
    if kind not in ("tool", "invoke", "decide", "foreach"):
        return None
    if not node.args:
        raise PlanSyntaxError("Actions require a constant qualified ID", node)
    identifier = _constant(node.args[0], str)
    definitions = tools if kind == "tool" else decisions if kind == "decide" else plans
    definition = definitions.get(identifier)
    if definition is None or definition.id != identifier:
        # Say what the identifier does name, so the author can use the right form.
        if kind != "tool" and identifier in tools:
            hint = f'; it is a tool: call it with tool("{identifier}", ...)'
        elif kind != "invoke" and kind != "foreach" and identifier in plans:
            hint = f'; it is a reusable plan: use invoke("{identifier}", ...)'
        elif kind != "decide" and identifier in decisions:
            hint = f'; it is a decision: use decide("{identifier}", ...)'
        else:
            hint = ""
        raise PlanSyntaxError(f"Unknown {kind} definition: {identifier}{hint}", node)
    parameters = dict(definition.parameters.fields)
    if any(keyword.arg is None for keyword in node.keywords):
        raise PlanSyntaxError("Keyword unpacking is unsupported", node)
    keywords = {keyword.arg: keyword.value for keyword in node.keywords}
    if len(keywords) != len(node.keywords):
        raise PlanSyntaxError("Duplicate action keyword", node)
    if kind == "foreach":
        if len(node.args) != 2 or set(keywords) - {"args", "item", "index", "max_items"}:
            raise PlanSyntaxError(
                "foreach requires (plan_id, collection) and args/item/index/max_items keywords",
                node,
            )
        arguments = _record_arguments(keywords["args"], parameters) if "args" in keywords else ()
        options = {
            name: _constant(keywords[name], typ)
            for name, typ in (("item", str), ("index", str), ("max_items", int))
            if name in keywords
        }
        return ForEach(
            identifier, expression(node.args[1]), arguments, bind=bind, **options
        ), SequenceType(definition.result)
    if len(node.args) == 2 and not keywords:
        arguments = _record_arguments(node.args[1], parameters)
    elif len(node.args) == 1:
        arguments = tuple(
            Binding(name, expression(value, parameters.get(name)))
            for name, value in keywords.items()
        )
    else:
        raise PlanSyntaxError("Supply named arguments or one argument record", node)
    if kind == "tool":
        return Call(identifier, arguments, bind), definition.result
    if kind == "decide":
        return Decide(definition, arguments, bind), definition.result
    return Invoke(identifier, arguments, bind), definition.result
