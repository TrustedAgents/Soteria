"""Universal safety and nonblocking checks for the acyclic plan fragment."""

from dataclasses import replace

from soteria.interfaces.configuration import ConfigurationSnapshot
from soteria.interfaces.policies import CheckPhase
from soteria.language.compilation import COMPILER_VERSION, CompilationError, compile_plan
from soteria.language.encoding import LANGUAGE_VERSION
from soteria.language.plan_encoding import plan_data
from soteria.language.plans import ChoiceMode, Decide, PlanDefinition, State, Terminal, Transition
from soteria.language.types import conforms
from soteria.language.validation import validate_plan
from soteria.language.values import fingerprint, freeze
from soteria.runtime.checks import CheckStatus, check_outcome, check_policies, check_precondition
from soteria.runtime.events import CallEvent, event_data
from soteria.verification.dafny.expressions import ExpressionEncoder, TranslationError
from soteria.verification.dafny.traces import TraceEncoder
from soteria.verification.reports import Assumption, Obligation, VerificationProgram

BACKEND_VERSION = "7"


def verification_premises(snapshot, plan, task_type, bindings, context, history):
    return freeze(
        {
            "configuration": snapshot.fingerprint,
            "plan": fingerprint(plan_data(plan)),
            "task_type": task_type,
            "bindings": freeze(bindings),
            "context": freeze(context),
            "history": fingerprint(freeze(tuple(event_data(event) for event in history))),
            "language": LANGUAGE_VERSION,
            "backend": BACKEND_VERSION,
            "compiler": COMPILER_VERSION,
        }
    )


def generate_plan(
    snapshot: ConfigurationSnapshot,
    plan: PlanDefinition,
    task_type: str,
    bindings: object,
    context: object = None,
    history: tuple[CallEvent, ...] = (),
    *,
    expansion_limit: int = 4096,
    compilation_cache=None,
) -> VerificationProgram:
    """Generate a proof for exact task inputs/history and every enabled plan path.

    Tool postconditions are explicit assumptions checked at runtime. Failures
    retain their attempted-call prefix and check safety before halting the model.
    Off-plan actions are outside this static proof and remain runtime mediated.
    """
    if type(expansion_limit) is not int or expansion_limit < 1:
        raise ValueError("Expansion limit must be a positive integer")
    bindings, context, history = (
        freeze(bindings),
        freeze({} if context is None else context),
        tuple(history),
    )
    if not conforms(bindings, plan.parameters):
        raise TranslationError("Plan bindings do not match its declared parameters")
    try:
        if (
            compilation_cache is not None
            and compilation_cache.snapshot.fingerprint != snapshot.fingerprint
        ):
            raise TranslationError("Compilation cache uses a different configuration")
        compiled = (
            compilation_cache.compile(plan)
            if compilation_cache is not None
            else compile_plan(
                plan,
                {tool.id: tool for tool in snapshot.tools},
                {item.id: item for item in snapshot.plans},
            )
        )
        builder = _PlanEncoder(
            snapshot, compiled.plan, task_type, bindings, context, history, expansion_limit
        )
        builder.premises = verification_premises(
            snapshot, plan, task_type, bindings, context, history
        )
        program = builder.generate()
        return replace(
            program,
            source_map=freeze(
                {
                    **dict(compiled.source_map),
                    "assertions": builder.assertion_map,
                    "history_assertions": builder.history_assertion_map,
                }
            ),
        )
    except CompilationError as exc:
        raise TranslationError(str(exc)) from exc
    except RecursionError as exc:
        raise TranslationError(
            "Translation nesting limit exceeded; no partial program is verified"
        ) from exc


class _PlanEncoder:
    def __init__(self, snapshot, plan, task_type, bindings, context, history, limit):
        self.snapshot, self.plan, self.task_type = snapshot, plan, task_type
        self.tools = {tool.id: tool for tool in snapshot.tools}
        self.analysis = validate_plan(plan, self.tools)
        self.schema = dict(self.analysis.schema)
        self.states = {state.id: state for state in plan.states}
        self.encoder = ExpressionEncoder()
        self.trace = TraceEncoder(
            self.encoder, self.tools, snapshot.task(task_type).context, context, history
        )
        self.premises = verification_premises(snapshot, plan, task_type, bindings, context, history)
        self.bindings = bindings
        self.context, self.history = context, history
        self.limit, self.expansions, self.counter = limit, 0, 0
        self.lines: list[str] = []
        self.location = plan.entry
        self.assertion_states = []
        self.history_assertions = []
        self.indent = 1
        self.obligations: dict[tuple[str, str, str], Obligation] = {}
        self.assumptions: dict[tuple[str, str], Assumption] = {}
        self.names = {
            name: self.encoder.field("plan_args", plan.parameters, name)
            for name, _ in plan.parameters.fields
        }
        self.names.update({name: f"local{i}" for i, (name, _) in enumerate(plan.variables.fields)})
        self.policies = snapshot.applicable_policies(task_type)
        for policy in self.policies:
            if not policy.specifications:
                self.obligation(
                    "policy", policy.id, unsupported="Policy has no formal specification"
                )
            for spec in policy.specifications:
                for phase in spec.phases:
                    self.obligation(
                        "policy",
                        spec.id,
                        phase.value,
                        unsupported="Argument derivation is runtime checked; Dafny lineage encoding is unsupported"
                        if spec.argument_sources
                        else "",
                    )

    def obligation(self, kind, subject, phase="", unsupported=""):
        key = kind, subject, phase
        if key not in self.obligations:
            self.obligations[key] = Obligation(
                f"o{len(self.obligations)}", kind, subject, phase, unsupported=unsupported
            )
        return key

    def line(self, text):
        self.lines.append("  " * self.indent + text)

    def assertion(self, text, key):
        self.line(f"assert {text};")
        self.assertion_states.append((len(self.lines), self.location))
        item = self.obligations[key]
        self.obligations[key] = replace(item, lines=item.lines + (len(self.lines),))

    def expression(self, expr, schema, names, key, lengths=None):
        encoded = self.encoder.encode(expr, schema, names, sequence_lengths=lengths)
        self.assertion(encoded.defined, key)
        return encoded.text

    def condition(self, expr, schema, names, key, lengths=None):
        self.assertion(self.expression(expr, schema, names, key, lengths), key)

    def policies_at(self, phase):
        for policy in self.policies:
            for spec in policy.specifications:
                if phase in spec.phases:
                    self.condition(
                        spec.formula,
                        self.trace.schema,
                        self.trace.names,
                        self.obligation("policy", spec.id, phase.value),
                        self.trace.sequence_lengths,
                    )

    def generate(self):
        e, plan = self.encoder, self.plan
        self.line(
            f"var plan_args: {e.type_name(plan.parameters)} := {e.value(self.bindings, plan.parameters)};"
        )
        for name, typ in plan.variables.fields:
            # Structural definite assignment ensures defaults cannot supply evidence.
            self.line(f"var {self.names[name]}: {e.type_name(typ)} := {e.default(typ)};")
        for line in self.trace.initialization:
            self.line(line)
        self.check_history()
        self.condition(
            plan.contract.requires,
            {"args": plan.parameters},
            {"args": "plan_args"},
            self.obligation("plan_precondition", plan.id),
        )
        self.state(self.states[plan.entry])
        header = (
            e.declarations
            + f"\n\n// Complete expansion: {self.expansions} states; limit: {self.limit}.\n"
            + "ghost method VerifyPlan() {\n"
        )
        offset = header.count("\n")
        self.assertion_map = freeze(
            {str(line + offset): state for line, state in self.assertion_states}
        )
        self.history_assertion_map = freeze(
            {str(line + offset): source for line, source in self.history_assertions}
        )
        obligations = tuple(
            replace(item, lines=tuple(line + offset for line in item.lines))
            for item in self.obligations.values()
        )
        assumptions = tuple(self.assumptions.values()) + (
            Assumption(
                "execution",
                plan.id,
                "Static paths use AUTO on-plan calls; deviations are monitored at runtime",
            ),
            Assumption(
                "termination",
                plan.id,
                "External tools may fail or not return; this is not a total-correctness proof",
            ),
        )
        return VerificationProgram(
            header + "\n".join(self.lines) + "\n}\n",
            obligations,
            assumptions,
            self.premises,
            symbols=("VerifyPlan", *e.helper_symbols),
        )

    def check_history(self):
        """Preserve past prefix breaches even when the new plan has no future calls."""

        def record(checks, kind, phase):
            for check in checks:
                if not check.required_now:
                    continue
                supported = check.status in (CheckStatus.SATISFIED, CheckStatus.VIOLATED)
                key = self.obligation(
                    kind,
                    check.id,
                    phase,
                    unsupported="" if supported else check.message or check.status.value,
                )
                if supported:
                    self.assertion(
                        "true" if check.status == CheckStatus.SATISFIED else "false", key
                    )
                    self.assertion_states.pop()  # A past event has no location in this candidate.
                    self.history_assertions.append(
                        (
                            len(self.lines),
                            {
                                "index": event.index,
                                "call": event.request.id,
                                "phase": phase.split(":", 1)[1],
                                "kind": kind,
                                "subject": check.id,
                            },
                        )
                    )

        for offset, event in enumerate(self.history):
            tool = self.tools[event.request.tool]
            record(
                (check_precondition(tool, event.request.arguments),),
                "history_contract",
                f"{event.index}:before_call",
            )
            record(
                check_outcome(tool, event.request.arguments, event.outcome),
                "history_contract",
                f"{event.index}:after_call",
            )
            for phase, prefix, pending in (
                (CheckPhase.BEFORE_CALL, self.history[:offset], event.request),
                (CheckPhase.AFTER_CALL, self.history[: offset + 1], None),
            ):
                record(
                    check_policies(
                        self.snapshot, self.task_type, self.context, prefix, phase, pending=pending
                    ),
                    "history_policy",
                    f"{event.index}:{phase.value}",
                )

    def state(self, state: State):
        previous, self.location = self.location, state.id
        try:
            self._state(state)
        finally:
            self.location = previous

    def _state(self, state: State):
        self.expansions += 1
        if self.expansions > self.limit:
            raise TranslationError("Plan expansion limit exceeded; no partial program is verified")
        if state.terminal is not None:
            if state.terminal == Terminal.ERROR:
                self.assertion("false", self.obligation("plan_integrity", state.id))
            if state.terminal == Terminal.ACCEPT:
                key = self.obligation("plan_postcondition", self.plan.id)
                output = self.expression(state.output, self.schema, self.names, key)
                self.condition(
                    self.plan.contract.ensures,
                    {"args": self.plan.parameters, "result": self.plan.result},
                    {"args": "plan_args", "result": output},
                    key,
                )
                self.policies_at(CheckPhase.FINISH)
            self.line("return;")
            return
        if state.mode == ChoiceMode.ORDERED:
            self.ordered(state, 0)
            return
        guards = [self.guard(state, item) for item in state.transitions]
        self.assertion(
            " || ".join(f"({guard})" for guard in guards), self.obligation("nonblocking", state.id)
        )
        self.line("if {")
        self.indent += 1
        for transition, guard in zip(state.transitions, guards, strict=True):
            self.line(f"case ({guard}) =>")
            self.indent += 1
            self.transition(transition)
            self.indent -= 1
        self.indent -= 1
        self.line("}")

    def guard(self, state, transition):
        return self.expression(
            transition.guard,
            self.schema,
            self.names,
            self.obligation("guard", transition.id, state.id),
        )

    def ordered(self, state, index):
        if index == len(state.transitions):
            self.assertion("false", self.obligation("nonblocking", state.id))
            self.line("return;")
            return
        transition = state.transitions[index]
        guard = self.guard(state, transition)
        self.line(f"if ({guard}) {{")
        self.indent += 1
        self.transition(transition)
        self.indent -= 1
        self.line("} else {")
        self.indent += 1
        self.ordered(state, index + 1)
        self.indent -= 1
        self.line("}")

    def transition(self, transition: Transition):
        counts = self.trace.counts.copy()
        lengths = self.trace.nested_lengths.copy()
        try:
            self._transition(transition)
        finally:
            self.trace.counts = counts
            self.trace.nested_lengths = lengths

    def _transition(self, transition: Transition):
        if isinstance(transition.action, Decide):
            self.decide(transition)
        elif transition.action is not None:
            self.call(transition)
        for update in transition.updates:
            text = self.expression(
                update.value, self.schema, self.names, self.obligation("update", transition.id)
            )
            self.line(f"{self.names[update.name]} := {text};")
        self.state(self.states[transition.target])

    def call(self, transition):
        action = transition.action
        tool = self.tools[action.tool]
        self.counter += 1
        args, result = f"args{self.counter}", f"result{self.counter}"
        values = {
            binding.name: self.expression(
                binding.value, self.schema, self.names, self.obligation("arguments", transition.id)
            )
            for binding in action.arguments
        }
        self.line(f"var {args} := {self.encoder.construct(tool.parameters, values)};")
        schema, names = {"args": tool.parameters}, {"args": args}
        self.condition(
            tool.contract.requires,
            schema,
            names,
            self.obligation("tool_precondition", tool.id, transition.id),
        )
        for line in self.trace.attempt(tool.id, args, action.arguments):
            self.line(line)
        self.policies_at(CheckPhase.BEFORE_CALL)
        self.line("if * {")
        self.indent += 1
        self.policies_at(CheckPhase.AFTER_CALL)
        self.line("return;")
        self.indent -= 1
        self.line("}")
        self.line(f"var {result}: {self.encoder.type_name(tool.result)} :| true;")
        post = self.encoder.encode(
            tool.contract.ensures, {**schema, "result": tool.result}, {**names, "result": result}
        )
        self.line(f"assume {{:axiom}} ({post.defined}) && ({post.text});")
        self.assumptions["tool", tool.id] = Assumption(
            "tool_contract",
            tool.id,
            "Successful results have the declared type and satisfy their contract; checked after execution",
        )
        for line in self.trace.result(tool.id, args, result):
            self.line(line)
        self.policies_at(CheckPhase.AFTER_CALL)
        if action.bind is not None:
            self.line(f"{self.names[action.bind]} := {result};")

    def decide(self, transition):
        action = transition.action
        spec = action.specification
        self.counter += 1
        args, result = f"decision_args{self.counter}", f"decision_result{self.counter}"
        values = {
            binding.name: self.expression(
                binding.value,
                self.schema,
                self.names,
                self.obligation("decision_arguments", transition.id),
            )
            for binding in action.arguments
        }
        self.line(f"var {args} := {self.encoder.construct(spec.parameters, values)};")
        self.condition(
            spec.contract.requires,
            {"args": spec.parameters},
            {"args": args},
            self.obligation("decision_precondition", spec.id, transition.id),
        )
        self.line(f"var {result}: {self.encoder.type_name(spec.result)} :| true;")
        post = self.encoder.encode(
            spec.contract.ensures,
            {"args": spec.parameters, "result": spec.result},
            {"args": args, "result": result},
        )
        self.line(f"assume {{:axiom}} ({post.defined}) && ({post.text});")
        self.assumptions["decision", spec.id] = Assumption(
            "decision_contract",
            spec.id,
            "Opaque outputs have the declared type and checked postcondition; invalid bindings cannot advance execution. No derivation or termination guarantee is assumed",
        )
        if action.bind is not None:
            self.line(f"{self.names[action.bind]} := {result};")
