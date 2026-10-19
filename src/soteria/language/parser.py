"""Restricted Python plan authoring, compiled directly into immutable graphs."""

import ast
from dataclasses import dataclass, replace

from soteria.language.expressions import infer_type, literal
from soteria.language.plans import (
    Binding,
    ChoiceMode,
    PlanContract,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.python_actions import action, annotation
from soteria.language.python_expressions import PlanSyntaxError, expression, parse_syntax
from soteria.language.types import Primitive, RecordType
from soteria.language.validation import (
    PlanValidationError,
    validate_decisions,
    validate_library,
    validate_plan,
)
from soteria.language.values import FrozenMap, freeze


@dataclass(frozen=True, slots=True)
class ParsedPlan:
    plan: PlanDefinition
    source_map: FrozenMap


def parse_plan(
    source,
    *,
    plan_id,
    tools=None,
    plans=None,
    decisions=None,
    types=None,
    contract=None,
    filename="<plan>",
) -> ParsedPlan:
    tree = parse_syntax(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise PlanSyntaxError("A plan contains exactly one synchronous function definition")
    parser = _Parser(
        tree.body[0],
        plan_id,
        tools or {},
        plans or {},
        decisions or {},
        types or {},
        contract or PlanContract(),
        filename,
    )
    try:
        return parser.build()
    except PlanValidationError as exc:
        diagnostic = exc.diagnostics[0]
        raise PlanSyntaxError(
            str(exc), parser.nodes.get(diagnostic.state, parser.function)
        ) from exc
    except (TypeError, ValueError, RecursionError) as exc:
        if isinstance(exc, PlanSyntaxError):
            raise
        raise PlanSyntaxError(str(exc), parser.function) from exc


class _Parser:
    def __init__(self, function, identifier, tools, plans, decisions, types, contract, filename):
        self.function, self.identifier = function, identifier
        self.tools, self.plans, self.decisions, self.types = map(
            dict, (tools, plans, decisions, types)
        )
        self.contract, self.filename = contract, filename
        self.parameters, self.locals = {}, {}
        self.states, self.nodes = [], {}
        self.prepared, self.expressions = {}, {}
        self.counter = 0

    @property
    def schema(self):
        return {**self.parameters, **self.locals}

    def expr(self, node, expected=None):
        try:
            value = expression(node, expected)
            actual = infer_type(value, self.schema)
        except (TypeError, ValueError) as exc:
            if isinstance(exc, PlanSyntaxError):
                raise
            raise PlanSyntaxError(str(exc), node) from exc
        if expected is not None and actual != expected:
            raise PlanSyntaxError(f"Expected {expected!r}; got {actual!r}", node)
        return value

    def action(self, node, bind=None):
        try:
            return action(
                node, tools=self.tools, plans=self.plans, decisions=self.decisions, bind=bind
            )
        except (TypeError, ValueError) as exc:
            if isinstance(exc, PlanSyntaxError):
                raise
            raise PlanSyntaxError(str(exc), node) from exc

    def context(self, node, name, arguments):
        if (
            not isinstance(node, ast.With)
            or len(node.items) != 1
            or node.items[0].optional_vars is not None
        ):
            raise PlanSyntaxError(f"Expected with {name}(...)", node)
        call = node.items[0].context_expr
        if (
            not isinstance(call, ast.Call)
            or not isinstance(call.func, ast.Name)
            or call.func.id != name
            or len(call.args) != arguments
            or call.keywords
        ):
            raise PlanSyntaxError(f"Expected {name} with {arguments} positional arguments", node)
        return call.args

    def prepare(self, statements):
        for node in statements:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = (
                    node.target
                    if isinstance(node, ast.AnnAssign)
                    else node.targets[0]
                    if len(node.targets) == 1
                    else None
                )
                if not isinstance(target, ast.Name) or target.id in self.parameters:
                    raise PlanSyntaxError(
                        "Assignments bind one local name; inputs cannot be reassigned", node
                    )
                if node.value is None:
                    continue
                parsed = self.action(node.value, target.id)
                if parsed is None:
                    expr = self.expr(node.value, self.locals.get(target.id))
                    parsed_action, result = None, infer_type(expr, self.schema)
                    updates = (Binding(target.id, expr),)
                else:
                    parsed_action, result = parsed
                    updates = ()
                if target.id in self.locals and self.locals[target.id] != result:
                    raise PlanSyntaxError(
                        "Assignments to a local must have the same declared type", node
                    )
                self.locals[target.id] = result
                self.prepared[id(node)] = parsed_action, updates
            elif isinstance(node, ast.If):
                self.expressions[id(node)] = self.expr(node.test, Primitive.BOOL)
                self.prepare(node.body)
                self.prepare(node.orelse)
            elif isinstance(node, ast.With):
                self.context(node, "choose", 0)
                if not node.body:
                    raise PlanSyntaxError("Choice requires at least one option", node)
                for option in node.body:
                    (guard,) = self.context(option, "option", 1)
                    self.expressions[id(option)] = self.expr(guard, Primitive.BOOL)
                    self.prepare(option.body)
            elif isinstance(node, ast.Return):
                self.expressions[id(node)] = (
                    literal(None) if node.value is None else self.expr(node.value, self.result)
                )
            elif isinstance(node, ast.Assert):
                self.expressions[id(node)] = self.expr(node.test, Primitive.BOOL)
                if node.msg is not None and (
                    not isinstance(node.msg, ast.Constant) or type(node.msg.value) is not str
                ):
                    raise PlanSyntaxError("Assertion messages must be constant strings", node)
            elif isinstance(node, ast.Expr):
                parsed = self.action(node.value)
                if parsed is not None:
                    self.prepared[id(node)] = parsed[0], ()
                elif not (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "halt"
                    and not node.value.args
                    and not node.value.keywords
                ):
                    raise PlanSyntaxError(
                        "Expression statements must be declared actions or halt()", node
                    )
            elif not isinstance(node, ast.Pass):
                raise PlanSyntaxError(f"Unsupported statement: {type(node).__name__}", node)

    def fresh(self, node):
        self.counter += 1
        identifier = f"line_{node.lineno}_{node.col_offset}_{self.counter}"
        self.nodes[identifier] = node
        return identifier

    def block(self, statements, continuation):
        target = continuation
        for node in reversed(statements):
            if isinstance(node, ast.Pass) or isinstance(node, ast.AnnAssign) and node.value is None:
                continue
            identifier = self.fresh(node)
            if isinstance(node, ast.Return):
                state = State(
                    identifier, terminal=Terminal.ACCEPT, output=self.expressions[id(node)]
                )
            elif isinstance(node, ast.If):
                yes, no = self.block(node.body, target), self.block(node.orelse, target)
                state = State(
                    identifier,
                    (
                        Transition(identifier + "_if", yes, self.expressions[id(node)]),
                        Transition(identifier + "_else", no),
                    ),
                )
            elif isinstance(node, ast.With):
                state = State(
                    identifier,
                    tuple(
                        Transition(
                            f"{identifier}_option_{index}",
                            self.block(option.body, target),
                            self.expressions[id(option)],
                        )
                        for index, option in enumerate(node.body)
                    ),
                    ChoiceMode.NONDETERMINISTIC,
                )
            elif isinstance(node, ast.Assert):
                failure = self.fresh(node)
                self.states.append(
                    State(
                        failure,
                        terminal=Terminal.ERROR,
                        failure=node.msg.value
                        if node.msg is not None and node.msg.value
                        else f"Assertion failed at line {node.lineno}",
                    )
                )
                state = State(
                    identifier,
                    (
                        Transition(identifier + "_assert", target, self.expressions[id(node)]),
                        Transition(identifier + "_failed", failure),
                    ),
                )
            elif id(node) in self.prepared:
                step, updates = self.prepared[id(node)]
                state = State(
                    identifier,
                    (Transition(identifier + "_step", target, action=step, updates=updates),),
                )
            else:
                state = State(identifier, terminal=Terminal.HALT)
            self.states.append(state)
            target = identifier
        return target

    def build(self):
        function, args = self.function, self.function.args
        if type(self.filename) is not str:
            raise PlanSyntaxError("Source filename must be text", function)
        if (
            function.decorator_list
            or function.type_params
            or args.posonlyargs
            or args.kwonlyargs
            or args.vararg
            or args.kwarg
            or args.defaults
            or args.kw_defaults
        ):
            raise PlanSyntaxError(
                "Decorators, generics, defaults, and variadic parameters are unsupported", function
            )
        for arg in args.args:
            if arg.annotation is None or arg.arg in self.parameters:
                raise PlanSyntaxError("Inputs require unique names and explicit types", arg)
            self.parameters[arg.arg] = annotation(arg.annotation, self.types)
        self.result = annotation(function.returns, self.types)
        for node in ast.walk(function):
            if isinstance(node, ast.AnnAssign):
                if not isinstance(node.target, ast.Name) or node.target.id in self.parameters:
                    raise PlanSyntaxError("Annotations declare local names", node)
                typ = annotation(node.annotation, self.types)
                if node.target.id in self.locals and self.locals[node.target.id] != typ:
                    raise PlanSyntaxError("Conflicting local annotations", node)
                self.locals[node.target.id] = typ
        self.prepare(function.body)
        implicit = "implicit_return"
        self.nodes[implicit] = function
        self.states.append(State(implicit, terminal=Terminal.ACCEPT))
        entry = self.block(function.body, implicit)
        # Only the synthetic implicit return may be unused. Unreachable source
        # statements still receive normal structural diagnostics.
        if entry != implicit and not any(
            edge.target == implicit for state in self.states for edge in state.transitions
        ):
            self.states = [state for state in self.states if state.id != implicit]
        plan = PlanDefinition(
            self.identifier,
            entry,
            tuple(self.states),
            RecordType(tuple(self.parameters.items())),
            RecordType(tuple(self.locals.items())),
            self.result,
            self.contract,
        )
        validate_library(self.plans, self.tools)
        validate_plan(plan, self.tools, self.plans)
        validate_decisions((plan, *self.plans.values()))
        state_ids = {state.id for state in plan.states}
        locations = {
            identifier: {
                "file": self.filename,
                "line": node.lineno,
                "column": node.col_offset + 1,
                "end_line": node.end_lineno,
                "end_column": node.end_col_offset + 1,
            }
            for identifier, node in self.nodes.items()
            if identifier in state_ids
        }
        return ParsedPlan(replace(plan, source_map=freeze(locations)), freeze(locations))
