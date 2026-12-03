"""Which trace formulas can be checked once, at the end of a path.

A formula is prefix-closed when, whenever it holds on a trace, it also holds on
every prefix of that trace. For such a formula, one check on a terminal trace
covers every earlier call boundary, which is where the runtime monitor checks it.

A prefix keeps every row whose index is below its boundary ``k``, the attempt at
``k`` when that call is pending, and its result after the call returns. So if a
row is kept, every row with a strictly smaller index is kept, in every log.

The test is syntactic and conservative. ``closed(e, positive)`` means that the
truth of ``e`` on the full trace implies its truth on the prefix (for positive
polarity), given that every row variable in scope denotes a kept row:

- a subterm that reads no log is the same on both traces;
- ``all`` over a log in positive polarity ranges over fewer rows on the prefix;
- ``any`` over a log in positive polarity needs its witness kept, so its body must
  contain a conjunct ``x.index < y.index`` with ``y`` a row already in scope;
- quantifiers over values (not logs) range over the same items on both traces;
- everything else that reads a log is rejected: log quantifiers under negation,
  counts or lengths of logs, indexing into a log, and whole-log references.

A rejected formula is not necessarily wrong; it is checked at call boundaries.
"""

from soteria.language.expressions import (
    Field,
    Literal,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Record,
    Variable,
    dependencies,
)
from soteria.language.types import Primitive

_BOOL = Primitive.BOOL

LOGS = frozenset(("attempts", "results"))


def prefix_closed(formula) -> bool:
    return _closed(formula, True, frozenset())


def _reads_logs(expr) -> bool:
    return bool(dependencies(expr) & LOGS)


def _log_source(expr) -> bool:
    return (
        isinstance(expr, Field) and isinstance(expr.record, Variable) and expr.record.name in LOGS
    )


def _conjuncts(expr):
    if isinstance(expr, Operation) and expr.operator == Operator.AND:
        for operand in expr.operands:
            yield from _conjuncts(operand)
    else:
        yield expr


def conjuncts(expr) -> tuple:
    """The operands of a (possibly nested) conjunction; ``(expr,)`` for anything else."""
    return tuple(_conjuncts(expr))


def _index_of(expr):
    """The row variable ``x`` when ``expr`` is ``x.index``."""
    if isinstance(expr, Field) and expr.name == "index" and isinstance(expr.record, Variable):
        return expr.record.name
    return None


def _anchored(predicate, variable, kept) -> bool:
    for conjunct in _conjuncts(predicate):
        if not isinstance(conjunct, Operation):
            continue
        left, right = (
            conjunct.operands if conjunct.operator in (Operator.LT, Operator.GT) else (None, None)
        )
        if conjunct.operator == Operator.GT:
            left, right = right, left
        if left is not None and _index_of(left) == variable and _index_of(right) in kept:
            if _index_of(right) != variable:
                return True
    return False


def _closed(expr, positive, kept) -> bool:
    if not _reads_logs(expr):
        return True
    if isinstance(expr, Operation):
        if expr.operator == Operator.NOT:
            return _closed(expr.operands[0], not positive, kept)
        if expr.operator in (Operator.AND, Operator.OR):
            return all(_closed(operand, positive, kept) for operand in expr.operands)
        return False
    if isinstance(expr, Quantifier):
        if expr.kind == QuantifierKind.COUNT:
            return False
        if _log_source(expr.source):
            if not positive:
                return False
            if expr.kind == QuantifierKind.ANY and not _anchored(
                expr.predicate, expr.variable, kept
            ):
                return False
            return _closed(expr.predicate, True, kept | {expr.variable})
        if _reads_logs(expr.source):
            return False
        # The bound name now denotes a value, not a row; it cannot anchor a witness.
        return _closed(expr.predicate, positive, kept - {expr.variable})
    return False


def decided_by_history(formula) -> tuple:
    """Top-level ``all(P(c) for c in log)`` quantifiers whose recorded instances are settled.

    The body ``P(c)`` must be past-local: its value and definedness do not change
    when rows with an index above ``c.index`` are appended. Then an instance whose
    row ``c`` was recorded keeps the value the runtime monitor computed at that
    call's boundary, and the proof need not derive it again. The test is syntactic:

    - ``any``/``count`` over a log needs a conjunct ``x.index < y.index`` (or
      ``<=``) with ``y`` no later than ``c``, so later rows are never witnesses;
    - ``all`` over a log needs a disjunct ``x.index > y.index`` (or ``>=``) with
      ``y`` no later than ``c``, so later rows satisfy it trivially;
    - no indexing (a partial operation), whole-log reference, or log length.
    """
    found = []
    for conjunct in _conjuncts(formula):
        if (
            isinstance(conjunct, Quantifier)
            and conjunct.kind == QuantifierKind.ALL
            and _log_source(conjunct.source)
            and _past_local(conjunct.predicate, frozenset((conjunct.variable,)))
        ):
            found.append(conjunct)
    return tuple(found)


def checked_per_row(formula) -> tuple:
    """The conjuncts of ``formula`` when each is a past-local ``all`` over one log.

    Such a formula is the conjunction of ``P(c)`` over the rows ``c`` of its logs,
    and ``P(c)`` is final once every row with an index up to ``c.index`` exists. A
    checker can then evaluate each row once. Returns ``()`` for any other formula.
    """
    conjuncts = tuple(_conjuncts(formula))
    return conjuncts if decided_by_history(formula) == conjuncts else ()


def settled_by_certificate(formula) -> tuple:
    """Top-level ``all(P(c) for c in log)`` conjuncts a sub-plan's certificate settles.

    A certificate proves a rule over the sub-plan's own rows, from an empty trace.
    In a caller those rows follow the caller's earlier rows and may be followed by
    later ones. For the conjuncts returned here, ``P(c)`` for a row ``c`` of the
    sub-plan is nevertheless decided by the certificate:

    - it stays true when earlier rows are put in front (``_extends``): a witness
      among the sub-plan's rows is still there, and every ``all`` over a log holds
      for an earlier row through a disjunct ``w.index <= y.index`` with ``y`` a
      row of the sub-plan;
    - it stays true when later rows are appended, because it is past-local
      (``decided_by_history``).

    "No notification after a cancellation", ``all(all(c.index > n.index ...))``,
    is not returned: an earlier cancellation of the caller breaks it for the
    sub-plan's notification. The caller must also check that the formula compares
    row indices only with each other (``shift_invariant``).
    """
    return tuple(
        node
        for node in decided_by_history(formula)
        if _extends(node.predicate, True, frozenset((node.variable,)))
    )


def _extends(expr, positive, rows) -> bool:
    """Truth over the sub-plan's rows alone implies truth with earlier rows in front.

    ``rows`` holds the variables that denote rows of the sub-plan. With
    ``positive`` false the claim is about falsity instead.
    """
    if not _reads_logs(expr):
        return True
    if isinstance(expr, Operation):
        if expr.operator == Operator.NOT:
            return _extends(expr.operands[0], not positive, rows)
        if expr.operator in (Operator.AND, Operator.OR):
            return all(_extends(operand, positive, rows) for operand in expr.operands)
        return False
    if isinstance(expr, Quantifier):
        if expr.kind == QuantifierKind.COUNT:
            return False
        x = expr.variable
        if not _log_source(expr.source):
            return not _reads_logs(expr.source) and _extends(expr.predicate, positive, rows - {x})
        if (expr.kind == QuantifierKind.ALL) == positive:
            # Every earlier row must satisfy an ``all`` (falsify an ``any`` under
            # negation). It does through a part that only says it is earlier.
            if expr.kind == QuantifierKind.ALL:
                guarded = any(
                    _ordered(part, x, y) for part in _disjuncts(expr.predicate) for y in rows
                )
            else:
                guarded = any(
                    _ordered(part, y, x) for part in _conjuncts(expr.predicate) for y in rows
                )
            if not guarded:
                return False
        return _extends(expr.predicate, positive, rows | {x})
    return False


def _disjuncts(expr):
    if isinstance(expr, Operation) and expr.operator == Operator.OR:
        for operand in expr.operands:
            yield from _disjuncts(operand)
    else:
        yield expr


def _ordered(expr, earlier, later) -> bool:
    """``expr`` states ``earlier.index`` below (or equal to) ``later.index``."""
    if not isinstance(expr, Operation) or len(expr.operands) != 2:
        return False
    left, right = expr.operands
    if expr.operator in (Operator.GT, Operator.GE):
        left, right = right, left
    elif expr.operator not in (Operator.LT, Operator.LE):
        return False
    return _index_of(left) == earlier and _index_of(right) == later


def _past_local(expr, bounded) -> bool:
    """``bounded`` holds row variables whose index is at most the trigger's."""
    if isinstance(expr, Operation) and expr.operator == Operator.AT:
        return False
    if not _reads_logs(expr):
        return not _has_index(expr)
    if isinstance(expr, Operation):
        if expr.operator == Operator.LENGTH:
            return False
        return all(_past_local(operand, bounded) for operand in expr.operands)
    if isinstance(expr, Quantifier):
        if _log_source(expr.source):
            x = expr.variable
            if expr.kind == QuantifierKind.ALL:
                # Later rows satisfy a disjunct ``y.index <= x.index`` trivially.
                guarded = any(
                    _ordered(part, y, x) for part in _disjuncts(expr.predicate) for y in bounded
                )
            else:
                # Later rows falsify a conjunct ``x.index <= y.index``.
                guarded = any(
                    _ordered(part, x, y) for part in _conjuncts(expr.predicate) for y in bounded
                )
            return guarded and _past_local(expr.predicate, bounded | {x})
        if _reads_logs(expr.source):
            return False
        return _past_local(expr.source, bounded) and _past_local(
            expr.predicate, bounded - {expr.variable}
        )
    return False


def _has_index(expr) -> bool:
    """Whether ``expr`` contains a partial indexing operation."""
    if isinstance(expr, Operation):
        return expr.operator == Operator.AT or any(_has_index(item) for item in expr.operands)
    if isinstance(expr, Quantifier):
        return _has_index(expr.source) or _has_index(expr.predicate)
    if isinstance(expr, Field):
        return _has_index(expr.record)
    if hasattr(expr, "fields"):
        return any(_has_index(value) for _, value in expr.fields)
    return False


def trace_clause(effect):
    """A plan effect clause as a trace formula: ``added.attempts`` becomes ``attempts``.

    The result reads ``attempts`` and ``results`` like a policy formula, next to
    ``args`` and ``result``; over an invocation's own rows it has the value the
    effect clause has. ``added`` may only be read as ``added.<log>["tool"]``.
    """
    if isinstance(effect, Literal):
        return effect
    if isinstance(effect, Variable):
        if effect.name == "added":
            raise ValueError('Read added rows as added.attempts["tool"] or added.results["tool"]')
        return effect
    if isinstance(effect, Field):
        record = effect.record
        if (
            isinstance(record, Field)
            and record.record == Variable("added")
            and record.name in LOGS
        ):
            return Field(Variable(record.name), effect.name)
        return Field(trace_clause(record), effect.name)
    if isinstance(effect, Record):
        return Record(tuple((name, trace_clause(value)) for name, value in effect.fields))
    if isinstance(effect, Quantifier):
        return Quantifier(
            effect.kind,
            effect.variable,
            trace_clause(effect.source),
            trace_clause(effect.predicate),
        )
    return Operation(effect.operator, tuple(trace_clause(item) for item in effect.operands))


_COMPARISONS = frozenset(
    (Operator.EQ, Operator.NE, Operator.LT, Operator.LE, Operator.GT, Operator.GE)
)


def shift_invariant(formula) -> bool:
    """Whether a trace formula keeps its value when all row indices move by one offset.

    A sub-plan is certified from an empty trace. Inside a parent its rows are the
    same rows with larger indices, so what was proved about them carries over only
    for a formula that compares row indices with each other and uses them nowhere
    else. ``all(n.index <= 2 for n in log)`` is not such a formula: assumed over
    the sub-plan's rows in a parent, it would say that there are none.

    The test is syntactic and conservative. A row is a variable bound by a
    quantifier over a log, or an element of a log. A row may only be read through
    its fields, its ``index`` only as an operand of a comparison with another row
    index, and a log only as a quantifier source, under ``len``, or by position.
    """
    return _shiftable(formula, frozenset())


def _row(expr, rows) -> bool:
    if isinstance(expr, Variable):
        return expr.name in rows
    return (
        isinstance(expr, Operation)
        and expr.operator == Operator.AT
        and _log_source(expr.operands[0])
    )


def _row_readable(expr, rows) -> bool:
    return isinstance(expr, Variable) or _shiftable(expr.operands[1], rows)


def _row_index(expr, rows) -> bool:
    return isinstance(expr, Field) and expr.name == "index" and _row(expr.record, rows)


def _shiftable(expr, rows) -> bool:
    if isinstance(expr, Literal):
        return True
    if isinstance(expr, Variable):
        # A bare row or a whole trace record carries indices as ordinary values.
        return expr.name not in rows and expr.name not in LOGS
    if isinstance(expr, Field):
        if _log_source(expr):
            return False
        if _row(expr.record, rows):
            return expr.name != "index" and _row_readable(expr.record, rows)
        return _shiftable(expr.record, rows)
    if isinstance(expr, Record):
        return all(_shiftable(value, rows) for _, value in expr.fields)
    if isinstance(expr, Quantifier):
        if _log_source(expr.source):
            return _shiftable(expr.predicate, rows | {expr.variable})
        return _shiftable(expr.source, rows) and _shiftable(
            expr.predicate, rows - {expr.variable}
        )
    if expr.operator in _COMPARISONS and all(_row_index(item, rows) for item in expr.operands):
        return all(_row_readable(item.record, rows) for item in expr.operands)
    if expr.operator == Operator.LENGTH and _log_source(expr.operands[0]):
        return True
    return all(_shiftable(item, rows) for item in expr.operands)


def log_reads(expr) -> frozenset:
    """The ``(log, tool)`` pairs a trace formula reads; a whole-log reference is ``"*"``."""
    if isinstance(expr, Literal):
        return frozenset()
    if isinstance(expr, Variable):
        return frozenset({(expr.name, "*")}) if expr.name in LOGS else frozenset()
    if isinstance(expr, Field):
        if _log_source(expr):
            return frozenset({(expr.record.name, expr.name)})
        return log_reads(expr.record)
    if isinstance(expr, Quantifier):
        return log_reads(expr.source) | log_reads(expr.predicate)
    children = (child for _, child in expr.fields) if isinstance(expr, Record) else expr.operands
    return frozenset().union(*(log_reads(child) for child in children))


def element_reads(expr) -> frozenset:
    """Names of the fields ``expr`` reads other than only for their length.

    A solver that instantiates quantified facts at terms it has can use a fact
    about the elements of a sequence only where some formula names an element of
    it: a quantifier over it, an index into it, a comparison of it. Taking its
    length names no element.
    """
    if isinstance(expr, (Literal, Variable)):
        return frozenset()
    if isinstance(expr, Field):
        return element_reads(expr.record) | {expr.name}
    if isinstance(expr, Quantifier):
        return element_reads(expr.source) | element_reads(expr.predicate)
    if isinstance(expr, Record):
        return frozenset().union(*(element_reads(value) for _, value in expr.fields))
    if expr.operator == Operator.LENGTH and isinstance(expr.operands[0], Field):
        return element_reads(expr.operands[0].record)
    return frozenset().union(*(element_reads(operand) for operand in expr.operands))


def _without_inert(expr, read):
    """``expr`` without the conjuncts ``all(P(x) for x in s)`` over unread fields ``s``."""
    if isinstance(expr, Operation) and expr.operator == Operator.AND:
        kept = [part for part in (_without_inert(item, read) for item in expr.operands) if part]
        if len(kept) == len(expr.operands) and all(
            new is old for new, old in zip(kept, expr.operands)
        ):
            return expr
        result = None
        for part in kept:
            result = part if result is None else Operation(Operator.AND, (result, part))
        return result
    if isinstance(expr, Quantifier) and expr.kind == QuantifierKind.ALL:
        if isinstance(expr.source, Field) and expr.source.name not in read:
            return None
        body = _without_inert(expr.predicate, read)
        if body is expr.predicate:
            return expr
        return None if body is None else Quantifier(expr.kind, expr.variable, expr.source, body)
    return expr


def usable_postcondition(ensures, read):
    """A tool postcondition without the facts no formula of a proof can use.

    ``read`` is ``element_reads`` of every other formula of the proof. A conjunct
    ``all(P(x) for x in s)``, at the top or inside another such ``all``, is left
    out when nothing names an element of ``s``: neither those formulas nor what is
    kept of the postcondition itself. Leaving a conjunct out of an assumption
    weakens it, so every proof found from the result is a proof from the full
    postcondition. The runtime still checks the full postcondition on every result.
    """
    read = set(read)
    while True:
        kept = _without_inert(ensures, read)
        if kept is None:
            return Literal(True, _BOOL)
        more = element_reads(kept) - read
        if not more:
            return kept
        read |= more
