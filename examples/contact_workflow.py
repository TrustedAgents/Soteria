"""Verify a contact workflow and deliver through either of two safe alternatives.

Run with an installed Soteria package and Dafny 4.10 on PATH (or SOTERIA_DAFNY):
    python -m examples.contact_workflow
The tools below are in-memory fixtures; no actual messages are sent.
"""

from soteria import (
    CheckPhase,
    Effects,
    PlanDefinition,
    Policy,
    RecordType,
    Soteria,
    Specification,
    TaskType,
    ToolContract,
    ToolDefinition,
)
from soteria.adapters.execution import CallableExecutor
from soteria.language.expressions import (
    Field,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Variable,
    literal,
)
from soteria.language.plans import (
    Binding,
    Call,
    ChoiceMode,
    PlanContract,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import Primitive
from soteria.runtime.events import CallRequest

STRING, UNIT = Primitive.STRING, Primitive.UNIT
CONTACT = RecordType((("email", STRING), ("phone", STRING)))
CONTEXT = RecordType((("recipient", STRING), ("message", STRING)))
SEND_ARGS = RecordType((("address", STRING), ("message", STRING)))
TASK_ID = "contact.deliver"


def op(operator, *args):
    return Operation(operator, args)


def nonempty(expr):
    return op(Operator.NE, expr, literal(""))


LOOKUP = ToolDefinition(
    "contact.lookup",
    RecordType((("name", STRING),)),
    CONTACT,
    ToolContract(
        ensures=op(
            Operator.OR,
            nonempty(Field(Variable("result"), "email")),
            nonempty(Field(Variable("result"), "phone")),
        )
    ),
    Effects(("contacts",), ()),
    "Look up an intended recipient's contact details",
)
EMAIL = ToolDefinition(
    "contact.email",
    SEND_ARGS,
    UNIT,
    ToolContract(
        requires=op(
            Operator.AND,
            nonempty(Field(Variable("args"), "address")),
            nonempty(Field(Variable("args"), "message")),
        )
    ),
    Effects((), ("messages",)),
    "Send an email",
)
SMS = ToolDefinition("contact.sms", SEND_ARGS, UNIT, EMAIL.contract, EMAIL.effects, "Send an SMS")


class ContactTools:
    namespace, version, types = "contact.tools", "1", ()
    tools = (LOOKUP, EMAIL, SMS)


def delivery_plan():
    def send(tool, field):
        return Call(
            tool.id,
            (
                Binding("address", Field(Variable("contact"), field)),
                Binding("message", Variable("message")),
            ),
        )

    return PlanDefinition(
        "contact.notify",
        "lookup",
        (
            State(
                "lookup",
                (
                    Transition(
                        "lookup",
                        "choose",
                        action=Call(
                            LOOKUP.id, (Binding("name", Variable("recipient")),), bind="contact"
                        ),
                    ),
                ),
            ),
            State(
                "choose",
                (
                    Transition(
                        "choose_email", "email", nonempty(Field(Variable("contact"), "email"))
                    ),
                    Transition("choose_sms", "sms", nonempty(Field(Variable("contact"), "phone"))),
                ),
                ChoiceMode.NONDETERMINISTIC,
            ),
            State("email", (Transition("email", "done", action=send(EMAIL, "email")),)),
            State("sms", (Transition("sms", "done", action=send(SMS, "phone")),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
        parameters=CONTEXT,
        variables=RecordType((("contact", CONTACT),)),
        contract=PlanContract(requires=nonempty(Field(Variable("args"), "message"))),
    )


class ContactPlans:
    namespace, version, types = "contact.plans", "1", ()
    plans = (delivery_plan(),)


def delivery_rule(tool, field):
    sent, lookup, task = Variable("send"), Variable("lookup"), Variable("task")
    conditions = (
        op(Operator.LT, Field(lookup, "index"), Field(sent, "index")),
        op(Operator.EQ, Field(Field(lookup, "args"), "name"), Field(task, "recipient")),
        op(
            Operator.EQ,
            Field(Field(lookup, "result"), field),
            Field(Field(sent, "args"), "address"),
        ),
        op(Operator.EQ, Field(Field(sent, "args"), "message"), Field(task, "message")),
    )
    predicate = conditions[0]
    for condition in conditions[1:]:
        predicate = op(Operator.AND, predicate, condition)
    return Quantifier(
        QuantifierKind.ALL,
        "send",
        Field(Variable("attempts"), tool.id),
        Quantifier(QuantifierKind.ANY, "lookup", Field(Variable("results"), LOOKUP.id), predicate),
    )


class ContactPolicies:
    namespace, version, types = "contact.delivery_rules", "1", ()
    policies = (
        Policy(
            "contact.authorized_delivery",
            "Send the task message only to a looked-up recipient",
            (
                Specification("contact.email_authorized", delivery_rule(EMAIL, "email")),
                Specification("contact.sms_authorized", delivery_rule(SMS, "phone")),
            ),
            (TASK_ID,),
        ),
        Policy(
            "contact.completed_delivery",
            "At least one delivery must succeed",
            (
                Specification(
                    "contact.delivered",
                    op(
                        Operator.OR,
                        Quantifier(
                            QuantifierKind.ANY,
                            "email",
                            Field(Variable("results"), EMAIL.id),
                            literal(True),
                        ),
                        Quantifier(
                            QuantifierKind.ANY,
                            "sms",
                            Field(Variable("results"), SMS.id),
                            literal(True),
                        ),
                    ),
                    (CheckPhase.FINISH,),
                ),
            ),
            (TASK_ID,),
        ),
    )


TASK = TaskType(
    TASK_ID,
    required_policy_sets=(ContactPolicies.namespace,),
    relevant_plans=("contact.notify",),
    context=CONTEXT,
)


def make_engine(*, dafny=None):
    sent = []
    executor = CallableExecutor(
        ContactTools.tools,
        {
            LOOKUP.id: lambda name: {"email": "ada@example.test", "phone": "+15550001"},
            EMAIL.id: lambda address, message: sent.append(("email", address, message)),
            SMS.id: lambda address, message: sent.append(("sms", address, message)),
        },
    )
    engine = Soteria(
        tools=(ContactTools(),),
        plans=(ContactPlans(),),
        policies=(ContactPolicies(),),
        task_types=(TASK,),
        executor=executor,
        dafny=dafny,
    )
    return engine, sent


def main():
    engine, sent = make_engine()
    inputs = {"recipient": "Ada", "message": "Your reservation is confirmed."}
    session = engine.start_session(TASK.id, inputs)
    artifact = session.verify(delivery_plan(), inputs)
    if not artifact.report.proved:
        raise RuntimeError(artifact.report.diagnostics)
    session.install_plan(artifact, inputs)
    lookup = engine.execute(session, CallRequest("lookup-1", LOOKUP.id, {"name": "Ada"}))
    if lookup.feedback is None or any(check.blocks for check in lookup.feedback.checks):
        raise RuntimeError("Contact lookup was not established")
    address = lookup.feedback.event.outcome.result["email"]
    engine.execute(
        session,
        CallRequest("email-1", EMAIL.id, {"address": address, "message": inputs["message"]}),
    )
    completion = session.before_finish()
    print(
        f"Verified: {artifact.report.proved}; completed: {completion.allowed}; fixture deliveries: {sent}"
    )
    if not completion.allowed:
        raise RuntimeError("Completion checks failed")


if __name__ == "__main__":
    main()
