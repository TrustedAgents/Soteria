"""Universal safety and nonblocking checks for the acyclic plan fragment."""

from dataclasses import replace

from soteria.interfaces.configuration import ConfigurationSnapshot
from soteria.interfaces.policies import CheckPhase
from soteria.language.compilation import COMPILER_VERSION, CompilationError, compile_plan
from soteria.language.encoding import LANGUAGE_VERSION
from soteria.language.expressions import Record, dependencies
from soteria.language.plan_encoding import plan_data
from soteria.language.plans import ChoiceMode, Decide, PlanDefinition, State, Terminal, Transition
from soteria.language.types import conforms
from soteria.language.validation import validate_plan
from soteria.language.values import fingerprint, freeze
from soteria.runtime.checks import CheckStatus, PolicyChecker, check_outcome, check_precondition
from soteria.runtime.events import CallEvent, event_data
from soteria.runtime.evidence import intersects
from soteria.runtime.provenance_checks import check_argument_sources
from soteria.verification.dafny.expressions import ExpressionEncoder, TranslationError
from soteria.verification.dafny.lineage import DECLARATIONS as LINEAGE_DECLARATIONS
from soteria.verification.dafny.lineage import LineageEncoder
from soteria.verification.dafny.traces import TraceEncoder
from soteria.verification.reports import Assumption, Obligation, VerificationProgram

BACKEND_VERSION = "8"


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
    universal_inputs: bool = False,
    summary_reads=None,
    summary_outcomes=None,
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
    if not universal_inputs and not conforms(bindings, plan.parameters):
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
            snapshot,
            compiled.plan,
            task_type,
            bindings,
            context,
            history,
            expansion_limit,
            compiled.argument_snapshots,
            universal_inputs=universal_inputs,
            summary_reads=summary_reads,
            summary_outcomes=summary_outcomes,
        )
        builder.premises = verification_premises(
            snapshot, plan, task_type, bindings, context, history
        )
        if universal_inputs:
            builder.premises = freeze(
                {**dict(builder.premises), "verification_scope": "universal_contract"}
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
    def __init__(
        self,
        snapshot,
        plan,
        task_type,
        bindings,
        context,
        history,
        limit,
        argument_snapshots=(),
        *,
        universal_inputs=False,
        summary_reads=None,
        summary_outcomes=None,
    ):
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
        self.availability = {
            name: f"available{i}" for i, (name, _) in enumerate(plan.variables.fields)
        }
        self.dependencies = {
            name: f"dependencies{i}" for i, (name, _) in enumerate(plan.variables.fields)
        }
        self.observations = {}
        self.argument_snapshots = frozenset(argument_snapshots)
        self.universal_inputs = universal_inputs
        self.summary_reads = summary_reads or {}
        self.summary_outcomes = summary_outcomes or {}
        self.policies = snapshot.applicable_policies(task_type)
        self.lineage_specs = tuple(
            spec
            for policy in self.policies
            for spec in policy.specifications
            if spec.argument_sources
        )
        self.lineage = LineageEncoder(self) if self.lineage_specs else None
        self.origin_checks = {spec.id: f"origin_ok{i}" for i, spec in enumerate(self.lineage_specs)}
        self.unsupported_lineage = set()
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
                    )

    def obligation(self, kind, subject, phase="", unsupported=""):
        key = kind, subject, phase
        if key not in self.obligations:
            self.obligations[key] = Obligation(
                f"o{len(self.obligations)}", kind, subject, phase, unsupported=unsupported
            )
        elif unsupported:
            self.obligations[key] = replace(self.obligations[key], unsupported=unsupported)
        return key

    def line(self, text):
        self.lines.append("  " * self.indent + text)

    def assertion(self, text, key):
        self.line(f"assert {text};")
        self.assertion_states.append((len(self.lines), self.location))
        item = self.obligations[key]
        self.obligations[key] = replace(item, lines=item.lines + (len(self.lines),))

    def expression(self, expr, schema, names, key, lengths=None):
        encoded = self.encoder.encode(
            expr,
            schema,
            names,
            sequence_lengths=lengths,
            availability=self.availability if names is self.names else None,
        )
        self.assertion(encoded.defined, key)
        if encoded.available != "true":
            self.assertion(encoded.available, self.obligation("freshness", key[1], key[2]))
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
                    if spec.id in self.origin_checks:
                        self.assertion(
                            self.origin_checks[spec.id],
                            self.obligation("policy", spec.id, phase.value),
                        )

    def generate(self):
        e, plan = self.encoder, self.plan
        if not self.universal_inputs:
            self.line(
                f"var plan_args: {e.type_name(plan.parameters)} := {e.value(self.bindings, plan.parameters)};"
            )
        for name, typ in plan.variables.fields:
            # Structural definite assignment ensures defaults cannot supply evidence.
            self.line(f"var {self.names[name]}: {e.type_name(typ)} := {e.default(typ)};")
            self.line(f"var {self.availability[name]}: bool := false;")
            self.line(f"var {self.dependencies[name]}: set<int> := {{}};")
            if self.lineage:
                self.line(f"var {self.lineage.names[name]}: ValueLineage := NoLineage;")
        for spec in self.lineage_specs:
            historical = check_argument_sources(spec, self.tools, self.history)
            if historical.status not in (CheckStatus.SATISFIED, CheckStatus.VIOLATED):
                for phase in spec.phases:
                    self.obligation("policy", spec.id, phase.value, unsupported=historical.message)
            value = "true" if historical.status == CheckStatus.SATISFIED else "false"
            self.line(f"var {self.origin_checks[spec.id]}: bool := {value};")
        for line in self.trace.initialization:
            self.line(line)
        self.check_history()
        if self.universal_inputs:
            self.assertion("true", self.obligation("contract_domain", plan.id))
            pre = e.encode(plan.contract.requires, {"args": plan.parameters}, {"args": "plan_args"})
            self.line(f"assume {{:axiom}} ({pre.defined}) && ({pre.text});")
            self.assumptions["domain", plan.id] = Assumption(
                "contract_domain", plan.id, "Every typed input satisfying the declared precondition"
            )
        else:
            self.condition(
                plan.contract.requires,
                {"args": plan.parameters},
                {"args": "plan_args"},
                self.obligation("plan_precondition", plan.id),
            )
        self.graph()
        header = (
            e.declarations
            + (LINEAGE_DECLARATIONS if self.lineage else "")
            + f"\n\n// {'Shared graph' if self.shared_blocks else 'Bounded paths'}: {self.expansions} states; limit: {self.limit}.\n"
            + (
                f"ghost method VerifyPlan(plan_args: {e.type_name(plan.parameters)}) {{\n"
                if self.universal_inputs
                else "ghost method VerifyPlan() {\n"
            )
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
            symbols=("VerifyPlan", *e.helper_symbols, *(("HasOrigin",) if self.lineage else ())),
        )

    def graph(self):
        """Emit each acyclic block once, merging actual symbolic state at joins.

        Dafny's branch joins retain the guarded incoming values, trace, and
        availability. Only shape facts equal on every predecessor are used as
        finite-expansion hints; differing trace lengths remain symbolic.
        """
        # Small policy-heavy plans benefit from retaining per-path finite trace
        # shapes. Bound that fallback independently of the public generation
        # limit; larger graphs always share joins and cannot expand exponentially.
        costs = {}
        for name in reversed(self.analysis.order):
            costs[name] = min(
                513, 1 + sum(costs[edge.target] for edge in self.states[name].transitions)
            )
        self.shared_blocks = not self.policies or costs[self.plan.entry] > min(512, self.limit)
        if not self.shared_blocks:
            self.state(self.states[self.plan.entry])
            return
        self.state_numbers = {state: index for index, state in enumerate(self.analysis.order)}
        self.incoming = {state: [] for state in self.states}
        self.incoming[self.plan.entry].append(
            (self.trace.counts.copy(), self.trace.nested_lengths.copy(), set())
        )
        self.line(f"var control: int := {self.state_numbers[self.plan.entry]};")
        for state_id in self.analysis.order:
            incoming = self.incoming[state_id]
            self.trace.counts = {
                key: value if all(counts[key] == value for counts, _, _ in incoming) else None
                for key, value in incoming[0][0].items()
            }
            self.trace.nested_lengths = {
                key: value
                for key, value in incoming[0][1].items()
                if all(lengths.get(key) == value for _, lengths, _ in incoming)
            }
            self.unsupported_lineage = set().union(*(unsupported for _, _, unsupported in incoming))
            self.line(f"if control == {self.state_numbers[state_id]} {{")
            self.indent += 1
            self.state(self.states[state_id])
            self.indent -= 1
            self.line("}")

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

        checker = PolicyChecker(self.snapshot, self.task_type, self.context)
        for event in self.history:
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
            for phase in (CheckPhase.BEFORE_CALL, CheckPhase.AFTER_CALL):
                if phase == CheckPhase.AFTER_CALL:
                    checker.append(event)
                record(
                    checker.check_current(
                        phase, pending=event.request if phase == CheckPhase.BEFORE_CALL else None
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
        unsupported = self.unsupported_lineage.copy()
        try:
            self._transition(transition)
        finally:
            self.trace.counts = counts
            self.trace.nested_lengths = lengths
            self.unsupported_lineage = unsupported

    def _transition(self, transition: Transition):
        if isinstance(transition.action, Decide):
            self.decide(transition)
        elif transition.action is not None:
            self.call(transition)
        for update in transition.updates:
            text = self.expression(
                update.value, self.schema, self.names, self.obligation("update", transition.id)
            )
            sources = "{}" if update.name in self.argument_snapshots else self.sources(update.value)
            if self.lineage:
                lineage = self.lineage.expression(update.value)
                if self.lineage.supported(update.value, self.unsupported_lineage):
                    self.unsupported_lineage.discard(update.name)
                else:
                    self.unsupported_lineage.add(update.name)
                self.line(f"{self.lineage.names[update.name]} := {lineage};")
            self.line(
                f"{self.names[update.name]}, {self.dependencies[update.name]}, {self.availability[update.name]} := {text}, {sources}, true;"
            )
        if transition.action is not None and not isinstance(transition.action, Decide):
            self.invalidate(transition.action.tool, self.counter)
        if self.shared_blocks:
            self.line(f"control := {self.state_numbers[transition.target]};")
            self.incoming[transition.target].append(
                (
                    self.trace.counts.copy(),
                    self.trace.nested_lengths.copy(),
                    self.unsupported_lineage.copy(),
                )
            )
        else:
            self.state(self.states[transition.target])

    def sources(self, expr):
        return (
            " + ".join(
                self.dependencies[name]
                for name in sorted(dependencies(expr))
                if name in self.dependencies
            )
            or "{}"
        )

    def invalidate(self, tool_id, current):
        stale = [
            str(index)
            for index, reads in self.observations.items()
            if index != current and intersects(self.tools[tool_id].effects.writes, reads)
        ]
        if not stale:
            return
        invalidated = "{" + ", ".join(stale) + "}"
        for name in self.dependencies:
            self.line(f"if {self.dependencies[name]} * {invalidated} != {{}} {{")
            self.indent += 1
            self.line(f"{self.availability[name]}, {self.dependencies[name]} := false, {{}};")
            self.indent -= 1
            self.line("}")

    def call(self, transition):
        action = transition.action
        tool = self.tools[action.tool]
        self.counter += 1
        self.observations[self.counter] = tool.effects.reads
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
        self.capture_lineage(action)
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
            self.line(
                f"{self.availability[action.bind]}, {self.dependencies[action.bind]} := true, {{{self.counter}}};"
            )
            if self.lineage:
                self.line(
                    f"{self.lineage.names[action.bind]} := {self.lineage.source(self.counter, tool.id)};"
                )
                self.unsupported_lineage.discard(action.bind)

    def capture_lineage(self, action):
        if not self.lineage:
            return
        expression = Record(tuple((binding.name, binding.value) for binding in action.arguments))
        lineage = self.lineage.expression(expression)
        for spec in self.lineage_specs:
            for requirement in spec.argument_sources:
                if requirement.tool != action.tool:
                    continue
                if not self.lineage.supported(
                    expression, self.unsupported_lineage, requirement.argument_path
                ):
                    for phase in spec.phases:
                        self.obligation(
                            "policy",
                            spec.id,
                            phase.value,
                            unsupported="Dynamic-index, constructed-sequence, or quantified lineage is unsupported",
                        )
                name = self.origin_checks[spec.id]
                self.line(
                    f"{name} := {name} && ({self.lineage.requirement(lineage, requirement)});"
                )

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
        if self.summary_outcomes.get(spec.id):
            self.line("if * { return; }")
        self.line(f"var {result}: {self.encoder.type_name(spec.result)} :| true;")
        post = self.encoder.encode(
            spec.contract.ensures,
            {"args": spec.parameters, "result": spec.result},
            {"args": args, "result": result},
        )
        self.line(f"assume {{:axiom}} ({post.defined}) && ({post.text});")
        self.assumptions["decision", spec.id] = Assumption(
            "subplan_summary" if spec.id in self.summary_reads else "decision_contract",
            spec.id,
            "Opaque outputs have the declared type and checked postcondition; invalid bindings cannot advance execution. No derivation or termination guarantee is assumed",
        )
        if action.bind is not None:
            sources = (
                " + ".join(self.sources(binding.value) for binding in action.arguments) or "{}"
            )
            if spec.id in self.summary_reads:
                self.observations[self.counter] = self.summary_reads[spec.id]
                sources += f" + {{{self.counter}}}"
            self.line(
                f"{self.availability[action.bind]}, {self.dependencies[action.bind]} := true, {sources};"
            )
            self.line(f"{self.names[action.bind]} := {result};")
            if self.lineage:
                self.line(f"{self.lineage.names[action.bind]} := NoLineage;")
                self.unsupported_lineage.discard(action.bind)
