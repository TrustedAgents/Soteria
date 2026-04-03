"""
Expression DSL parser: string → z3 expression.

Syntax:
    expr     ::= or_expr
    or_expr  ::= and_expr ("OR"  and_expr)*
    and_expr ::= not_expr ("AND" not_expr)*
    not_expr ::= "NOT" not_expr | cmp_expr
    cmp_expr ::= add_expr ((">" | "<" | ">=" | "<=" | "==" | "!=") add_expr)?
    add_expr ::= mul_expr (("+" | "-") mul_expr)*
    mul_expr ::= postfix  (("*" | "/" | "%") postfix)*
    postfix  ::= atom ( "[" expr "]" | "." IDENTIFIER )*
    atom     ::= "(" expr ")"
               | "make_seq" "(" expr ("," expr)* ")"
               | custom_data
               | seq_atoms
               | literal
               | variable
    custom_data ::= IDENTIFIER "." IDENTIFIER "(" (expr ("," expr)*)? ")"
    seq_atoms ::=
               | "seq_len"        "(" expr ")"
               | "seq_at"         "(" expr "," expr ")"
               | "seq_extract"    "(" expr "," expr "," expr ")"
               | "seq_indexof"    "(" expr "," expr "," expr ")"
               | "seq_contains"   "(" expr "," expr ")"
               | "seq_prefixof"   "(" expr "," expr ")"
               | "seq_suffixof"   "(" expr "," expr ")"
               | "seq_replace"    "(" expr "," expr "," expr ")"
               | "seq_map"        "(" IDENTIFIER "->" expr "," expr ")"
               | "seq_mapi"       "(" IDENTIFIER "," IDENTIFIER "->" expr "," expr ")"
               | "seq_fold_left"  "(" IDENTIFIER "," IDENTIFIER "->" expr "," expr "," expr ")"
               | "seq_fold_lefti" "(" IDENTIFIER "," IDENTIFIER "," IDENTIFIER "->" expr "," expr "," expr ")"
               | "seq_all"        "(" IDENTIFIER "->" expr "," expr ")"
               | "seq_any"        "(" IDENTIFIER "->" expr "," expr ")"
               | "seq_count"      "(" IDENTIFIER "->" expr "," expr ")"
    literal  ::= INTEGER | FLOAT | STRING | "true" | "false"
    variable ::= "$__result__" | IDENTIFIER

``expr.field`` projects a named field out of a Z3 user-defined datatype
expression (postfix accessor shorthand).  The sort of ``expr`` must be a
``z3.DatatypeSortRef``; the field name must match one of the accessor names.

``expr[index]`` reads an element from an array or dictionary variable.
For seq sorts, ``s[i]`` is ``seq.nth`` (returns the element, not a sub-seq).

``make_seq(e1, e2, ...)`` constructs a Z3 sequence literal from one or more
expressions of the same sort.  ``make_seq`` is reserved.

Custom datatype operations use the ``IDENTIFIER "." IDENTIFIER "(" args ")"``
form, where the first identifier is the type name (looked up in ``sort_env``)
and the second identifies the operation:

  ``Type.ctor(e1, e2, ...)``  — construction: call constructor ``ctor`` with
      positional arguments in declaration order.  Zero-argument constructors
      use ``Type.ctor()``.

  ``Type.is_ctor(v)``         — recognition: returns ``true`` if ``v`` was
      built with constructor ``ctor``.  The prefix ``is_`` is mandatory.


Sequence builtins (``seq_*``) map directly to Z3 sequence operations.
For higher-order ops (``seq_map``, ``seq_mapi``, ``seq_fold_left``,
``seq_fold_lefti``), binder sorts are inferred from the sequence and init
arguments, which are parsed first internally even though they appear last
in the source text.

The parser takes two environments:
  env      — maps variable/parameter names to z3 sorts
  sort_env — maps type-name strings to DatatypeSortRef instances
"""

from __future__ import annotations

import re
import z3


from anchor.utils.exceptions import TokenizationError


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<STRING>'[^']*'|"[^"]*")     # string literals
      | (?P<FLOAT>\d+\.\d+)              # float before int
      | (?P<INT>\d+)                      # integer
      | (?P<OP>->|>=|<=|==|!=|>|<|\+|-|\*|/|%|,)        # operators (-> and == must precede >=/<=)
      | (?P<PAREN>[()])
      | (?P<BRACKET>[\[\]])               # square brackets
      | (?P<DOT>\.)                       # dot accessor
      | (?P<WORD>[A-Za-z_$][A-Za-z_0-9]*)  # identifiers and keywords
    )\s*
    """,
    re.VERBOSE,
)

_KEYWORDS = {"AND", "OR", "NOT", "true", "false", "True", "False"}

_SEQ_BUILTINS = frozenset({
    "seq_len", "seq_at", "seq_extract", "seq_indexof",
    "seq_contains", "seq_prefixof", "seq_suffixof", "seq_replace",
    "seq_map", "seq_mapi", "seq_fold_left", "seq_fold_lefti",
    "seq_all", "seq_any", "seq_count",
})


from anchor.utils.exceptions import IncompleteContextError


class _Token:
    __slots__ = ("kind", "value", "pos")

    def __init__(self, kind: str, value: str, pos: int = -1) -> None:
        self.kind = kind
        self.value = value
        self.pos = pos  # character offset in source text

    def __repr__(self) -> str:
        return f"Token({self.kind}, {self.value!r})"


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            snippet = text[max(0, pos - 10):pos + 10]
            char = text[pos]
            # Produce a context-aware fix hint
            if char in ('{', '}'):
                fix = (
                    "Braces are not valid inside expressions. "
                    "This usually means a 'call' or 'invoke' statement leaked into "
                    "an expression context (e.g., inside an invoke outcome branch). "
                    "Only variable updates (var = expr) and 'goto' are allowed in "
                    "accepted/halted branches."
                )
            elif char == '"':
                fix = (
                    "Double-quoted strings are not supported. "
                    "Use single quotes instead: 'hello'."
                )
            elif char in ('&', '|', '!'):
                fix = (
                    f"Character {char!r} is not a valid operator. "
                    f"Boolean operators must be uppercase keywords: AND, OR, NOT."
                )
            elif char == ';':
                fix = (
                    "Semicolons are not supported. "
                    "Each statement must be on its own line."
                )
            else:
                fix = (
                    "Check for missing operators between terms, unmatched parentheses, "
                    "or misspelled variable/function names. "
                    "Strings must use single quotes ('hello'). "
                    "Boolean operators must be uppercase (AND, OR, NOT)."
                )
            raise TokenizationError(
                f"Unexpected character {char!r} at col {pos} "
                f"(near ...{snippet!r}...)\n"
                f"  {text}\n"
                f"  {' ' * pos}^\n"
                f"Fix: {fix}"
            )
        # token_pos = start of the matched group (skip leading whitespace)
        token_pos = m.start(1) if m.lastindex else m.start()
        if m.group("STRING"):
            tokens.append(_Token("STRING", m.group("STRING")[1:-1], token_pos))
        elif m.group("FLOAT"):
            tokens.append(_Token("FLOAT", m.group("FLOAT"), token_pos))
        elif m.group("INT"):
            tokens.append(_Token("INT", m.group("INT"), token_pos))
        elif m.group("OP"):
            tokens.append(_Token("OP", m.group("OP"), token_pos))
        elif m.group("PAREN"):
            tokens.append(_Token("PAREN", m.group("PAREN"), token_pos))
        elif m.group("BRACKET"):
            tokens.append(_Token("BRACKET", m.group("BRACKET"), token_pos))
        elif m.group("DOT"):
            tokens.append(_Token("DOT", ".", token_pos))
        elif m.group("WORD"):
            w = m.group("WORD")
            if w in _KEYWORDS:
                tokens.append(_Token("KW", w, token_pos))
            else:
                tokens.append(_Token("ID", w, token_pos))
        pos = m.end()
    tokens.append(_Token("EOF", "", len(text)))
    return tokens


# ---------------------------------------------------------------------------
# Type environment
# ---------------------------------------------------------------------------

TypeEnv = dict[str, z3.SortRef]
"""Maps variable/parameter names to z3 sorts.

Standard keys:
  - Any plan variable name → its z3 sort (IntSort, StringSort, ArraySort, …)
  - ``'$__result__'``      → sort of the contract return value

Custom datatype support:
  Include ``variable_name → DatatypeSortRef`` entries so that dot-access
  can resolve field accessors at parse time.  Use ``to_z3_datatype()`` to
  build the sort from a Python data model, then add it to the env:

      gift_sort = to_z3_datatype(GiftCard)
      env = {"payment": gift_sort, "$__result__": gift_sort}
      parse_expr("payment.amount > 0", env)
"""

# ---------------------------------------------------------------------------
# Recursive descent parser
# ---------------------------------------------------------------------------

class _Parser:
    def __init__(self, tokens: list[_Token], env: TypeEnv, sort_env: dict[str, z3.SortRef], source: str = "") -> None:
        self.tokens = tokens
        self.env = env
        self.sort_env = sort_env
        self.pos = 0
        self.source = source

    def peek(self) -> _Token:
        return self.tokens[self.pos]

    def advance(self) -> _Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _loc(self, tok: _Token | None = None) -> str:
        """Format a location snippet for error messages.

        Shows the source text with a caret pointing at the token position.
        """
        if tok is None:
            tok = self.peek()
        if not self.source or tok.pos < 0:
            return ""
        col = tok.pos
        return f"\n  {self.source}\n  {' ' * col}^"

    def _error(self, msg: str, tok: _Token | None = None) -> SyntaxError:
        """Create a SyntaxError with location context."""
        loc = self._loc(tok)
        col_info = ""
        t = tok if tok is not None else self.peek()
        if t.pos >= 0:
            col_info = f" (col {t.pos})"
        return SyntaxError(f"{msg}{col_info}{loc}")

    def expect(self, kind: str, value: str | None = None) -> _Token:
        tok = self.advance()
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = f"{kind} {value!r}" if value is not None else kind
            raise self._error(
                f"Expected {expected}, got {tok}.\n"
                f"Fix: check for missing commas between arguments, unmatched parentheses, "
                f"or incorrect argument count in function calls.",
                tok
            )
        return tok

    # -- Grammar rules --

    def parse_expr(self) -> z3.ExprRef:
        return self.parse_or()

    def parse_or(self) -> z3.ExprRef:
        left = self.parse_and()
        while self.peek().kind == "KW" and self.peek().value == "OR":
            self.advance()
            right = self.parse_and()
            left = z3.Or(left, right)
        return left

    def parse_and(self) -> z3.ExprRef:
        left = self.parse_not()
        while self.peek().kind == "KW" and self.peek().value == "AND":
            self.advance()
            right = self.parse_not()
            left = z3.And(left, right)
        return left

    def parse_not(self) -> z3.ExprRef:
        if self.peek().kind == "KW" and self.peek().value == "NOT":
            not_tok = self.advance()
            operand = self.parse_not()
            try:
                return z3.Not(operand)
            except z3.z3types.Z3Exception as exc:
                raise self._error(
                    f"Cannot apply NOT to operand of sort {operand.sort()}: {exc}.\n"
                    f"Fix: NOT requires a boolean expression. Use comparison operators (==, !=, >, <) to produce a boolean first.",
                    not_tok
                )
        return self.parse_cmp()

    def parse_cmp(self) -> z3.ExprRef:
        left = self.parse_add()
        tok = self.peek()
        if tok.kind == "OP" and tok.value in (">", "<", ">=", "<=", "==", "!="):
            op_tok = self.advance()
            op = op_tok.value
            right = self.parse_add()
            try:
                if op == ">":
                    return left > right
                if op == "<":
                    return left < right
                if op == ">=":
                    return left >= right
                if op == "<=":
                    return left <= right
                if op == "==":
                    return left == right
                if op == "!=":
                    return left != right
            except z3.z3types.Z3Exception as exc:
                raise self._error(
                    f"Cannot apply '{op}' to {left.sort()} and {right.sort()}: {exc}.\n"
                    f"Fix: both sides of '{op}' must have compatible types. "
                    f"Strings compare with == only. Use .field to extract a typed field from a datatype.",
                    op_tok
                )
        return left

    def parse_add(self) -> z3.ExprRef:
        left = self.parse_mul()
        while self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            op_tok = self.advance()
            op = op_tok.value
            right = self.parse_mul()
            try:
                if op == "+":
                    if left.sort().kind() == z3.Z3_SEQ_SORT and left.sort() != z3.StringSort():
                        if right.sort() == left.sort().basis() and right.sort() != z3.StringSort():
                            left = z3.Concat(left, z3.Unit(right))
                            return left
                    if right.sort().kind() == z3.Z3_SEQ_SORT and right.sort() != z3.StringSort():
                        if left.sort() == right.sort().basis() and left.sort() != z3.StringSort():
                            left = z3.Concat(z3.Unit(left), right)
                            return left
                    left = left + right
                else:
                    left = left - right
            except z3.z3types.Z3Exception as exc:
                raise self._error(
                    f"Cannot apply '{op}' to {left.sort()} and {right.sort()}: {exc}.\n"
                    f"Fix: arithmetic operators (+, -) require int or real operands. "
                    f"For sequence concatenation, both sides must be sequences of the same type.",
                    op_tok
                )
        return left

    def parse_mul(self) -> z3.ExprRef:
        left = self.parse_postfix()
        while self.peek().kind == "OP" and self.peek().value in ("*", "/", "%"):
            op_tok = self.advance()
            op = op_tok.value
            right = self.parse_postfix()
            try:
                if op == "*":
                    left = left * right
                elif op == "/":
                    left = left / right
                else:
                    left = left % right
            except z3.z3types.Z3Exception as exc:
                raise self._error(
                    f"Cannot apply '{op}' to {left.sort()} and {right.sort()}: {exc}.\n"
                    f"Fix: *, /, % require int or real operands. "
                    f"Extract numeric fields with .field before arithmetic.",
                    op_tok
                )
        return left

    def parse_postfix(self) -> z3.ExprRef:
        """Parse postfix operators: expr[index] and expr.field (left-assoc)."""
        node = self.parse_atom()
        while True:
            tok = self.peek()
            # Array/dict access: expr[index]
            if tok.kind == "BRACKET" and tok.value == "[":
                self.advance()
                idx = self.parse_expr()
                self.expect("BRACKET", "]")
                if node.sort().kind() == z3.Z3_ARRAY_SORT:
                    node = z3.Select(node, idx)
                elif node.sort().kind() == z3.Z3_SEQ_SORT:
                    node = node[idx]
            # Field projection: expr.field
            elif tok.kind == "DOT":
                dot_tok = self.advance()
                field_tok = self.peek()
                if field_tok.kind != "ID":
                    raise self._error(
                        f"Expected a field name after '.', got {field_tok!r}", field_tok
                    )
                self.advance()
                sort = node.sort()
                if not isinstance(sort, z3.DatatypeSortRef):
                    raise self._error(
                        f"Dot access .{field_tok.value} requires a datatype (struct) sort, but expression has type {sort!r}.\n"
                        f"Fix: dot access is only valid on tool return values (e.g., reservation.cabin). "
                        f"For sequences use seq_at(s, i), for arrays use s[i].",
                        dot_tok
                    )
                found = False
                for ci in range(sort.num_constructors()):
                    ctor_arity = sort.constructor(ci).arity()
                    for ai in range(ctor_arity):
                        acc = sort.accessor(ci, ai)
                        if acc.name() == field_tok.value:
                            node = acc(node)
                            found = True
                            break
                    if found:
                        break
                if not found:
                    available = []
                    for ci in range(sort.num_constructors()):
                        for ai in range(sort.constructor(ci).arity()):
                            name = sort.accessor(ci, ai).name()
                            if name not in available:
                                available.append(name)
                    raise self._error(
                        f"Field {field_tok.value!r} not found in datatype {sort}.\n"
                        f"Fix: use one of the available fields: {available}. "
                        f"Check spelling and ensure you are accessing the correct variable.",
                        field_tok
                    )
            else:
                break
        return node

    def parse_atom(self) -> z3.ExprRef:
        tok = self.peek()

        # Unary minus
        if tok.kind == "OP" and tok.value == "-":
            self.advance()
            operand = self.parse_atom()
            return -operand

        # Parenthesized expression
        if tok.kind == "PAREN" and tok.value == "(":
            self.advance()
            expr = self.parse_expr()
            self.expect("PAREN", ")")
            return expr

        # Boolean literals
        if tok.kind == "KW" and tok.value in ("true", "True"):
            self.advance()
            return z3.BoolVal(True)
        if tok.kind == "KW" and tok.value in ("false", "False"):
            self.advance()
            return z3.BoolVal(False)

        # String literal
        if tok.kind == "STRING":
            self.advance()
            return z3.StringVal(tok.value)

        # Float literal
        if tok.kind == "FLOAT":
            self.advance()
            return z3.RealVal(tok.value)

        # Integer literal
        if tok.kind == "INT":
            self.advance()
            return z3.IntVal(int(tok.value))

        # ite(c, e1, e2) — conditional (z3.If)
        if tok.kind == "ID" and tok.value == "ite":
            self.advance()
            self.expect("PAREN", "(")
            cond = self.parse_expr()
            self.expect("OP", ",")
            then_ = self.parse_expr()
            self.expect("OP", ",")
            else_ = self.parse_expr()
            self.expect("PAREN", ")")
            return z3.If(cond, then_, else_)

        # make_seq(e1, e2, ...) — sequence literal
        if tok.kind == "ID" and tok.value == "make_seq":
            self.advance()
            self.expect("PAREN", "(")
            return self._parse_make_seq()

        # custom_data: Type.ctor(...) / Type.is_ctor(...) / Type.accessor(...)
        if tok.kind == "ID" and tok.value in self.sort_env or (any(tok.value == t.name() for t in self.sort_env.values() if hasattr(t, 'name'))):
            next_tok = self.tokens[self.pos + 1] if self.pos + 1 < len(self.tokens) else _Token("EOF", "")
            if next_tok.kind == "DOT":
                self.advance()          # consume Type
                self.advance()          # consume .
                fn_tok = self.expect("ID")
                self.expect("PAREN", "(")
                return self._parse_custom_data_call(tok.value, fn_tok.value, tok)

        # seq_* builtin functions
        if tok.kind == "ID" and tok.value in _SEQ_BUILTINS:
            self.advance()
            self.expect("PAREN", "(")
            return self._parse_seq_builtin(tok.value)

        # $__result__ — reserved sentinel for the action return value
        if tok.kind == "ID" and tok.value == "$__result__":
            self.advance()
            sort = self.env.get("$__result__", z3.IntSort())
            return z3.Const("$__result__", sort)

        # Variable / identifier
        if tok.kind == "ID":
            self.advance()
            name = tok.value
            sort = self.env.get(name)
            if sort is None:
                available = [k for k in self.env if not k.startswith("$")]
                raise IncompleteContextError(
                    f"Unknown variable {name!r} — not declared in inputs or assigned in a prior state.{self._loc(tok)}\n"
                    f"Fix: declare '{name}' in the inputs block with an initial value, "
                    f"or assign it via an update expression (e.g., '{name} = $__result__') in a preceding state. "
                    f"Available variables: {available}",
                    name
                )
            if sort.kind() == z3.Z3_ARRAY_SORT:
                return z3.Array(name, sort.domain(), sort.range())
            return z3.Const(name, sort)

        raise self._error(
            f"Unexpected token: {tok}.\n"
            f"Fix: check for missing operators between terms, unmatched parentheses, "
            f"or misspelled variable/function names.",
            tok
        )

    # -- Sequence helpers --

    def _parse_make_seq(self) -> z3.ExprRef:
        """make_seq(e1, e2, ...) — called after '(' consumed."""
        if self.peek().kind == "PAREN" and self.peek().value == ")":
            raise self._error(
                "make_seq requires at least one element to infer the element sort.\n"
                "Fix: provide at least one element, e.g., make_seq(1) or make_seq('a', 'b')."
            )
        elems = [self.parse_expr()]
        while self.peek().kind == "OP" and self.peek().value == ",":
            self.advance()
            elems.append(self.parse_expr())
        self.expect("PAREN", ")")

        elem_sort = elems[0].sort()
        result = z3.Unit(elems[0])
        for e in elems[1:]:
            if e.sort() != elem_sort:
                raise self._error(
                    f"make_seq: all elements must have the same type; "
                    f"expected {elem_sort}, got {e.sort()}.\n"
                    f"Fix: ensure all elements are the same type (all ints, all strings, etc.)."
                )
            result = z3.Concat(result, z3.Unit(e))
        return result

    def _parse_custom_data_call(self, type_name: str, fn_name: str, type_tok: _Token) -> z3.ExprRef:
        """Parse ``Type.fn(args)`` after ``(`` is consumed.

        Dispatches to one of three operations based on *fn_name*:

        * **Construction** — *fn_name* matches a constructor name:
          ``Type.ctor(e1, e2, ...)`` calls the constructor with positional args.
        * **Recognition** — *fn_name* is ``is_<ctor_name>``:
          ``Type.is_ctor(v)`` returns a boolean Z3 expression.
        """
        sort = self.sort_env.get(type_name)
        if sort is None:
            candidates = list(filter(lambda x: x.name() == type_name, self.sort_env.values()))
            if candidates:
                sort = candidates[0]
            else:
                raise self._error(
                    f"Unknown type {type_name!r}. "
                    "Make sure it is registered in the sort environment.",
                    type_tok
                )
        if not isinstance(sort, z3.DatatypeSortRef):
            raise self._error(
                f"{type_name!r} is not a datatype sort (got {sort!r}).",
                type_tok
            )
        num_ctors = sort.num_constructors()

        # Parse positional arguments (zero or more).
        args: list[z3.ExprRef] = []
        if not (self.peek().kind == "PAREN" and self.peek().value == ")"):
            args.append(self.parse_expr())
            while self.peek().kind == "OP" and self.peek().value == ",":
                self.advance()
                args.append(self.parse_expr())
        self.expect("PAREN", ")")

        # 1. Recognition: fn_name == "is_<ctor_name>"
        if fn_name.startswith("is_"):
            ctor_name = fn_name[3:]
            for i in range(num_ctors):
                if sort.constructor(i).name() == ctor_name:
                    if len(args) != 1:
                        raise self._error(
                            f"{type_name}.{fn_name}: recognizer takes exactly 1 argument, "
                            f"got {len(args)}",
                            type_tok
                        )
                    try:
                        return sort.recognizer(i)(args[0])
                    except z3.z3types.Z3Exception as exc:
                        raise self._error(f"{type_name}.{fn_name}: Z3 error: {exc}", type_tok)
            available = [sort.constructor(i).name() for i in range(num_ctors)]
            raise self._error(
                f"{type_name}.{fn_name}: no constructor named {ctor_name!r}. "
                f"Available constructors: {available}",
                type_tok
            )

        # 2. Construction: fn_name is a constructor name
        for i in range(num_ctors):
            ctor = sort.constructor(i)
            if ctor.name() == fn_name:
                if len(args) != ctor.arity():
                    raise self._error(
                        f"{type_name}.{fn_name}: constructor takes {ctor.arity()} "
                        f"argument(s), got {len(args)}",
                        type_tok
                    )
                mismatches = [
                    f"arg {j}: expected {ctor.domain(j)}, got {args[j].sort()}"
                    for j in range(ctor.arity())
                    if args[j].sort() != ctor.domain(j)
                ]
                if mismatches:
                    raise self._error(
                        f"{type_name}.{fn_name}: sort mismatch — {'; '.join(mismatches)}",
                        type_tok
                    )
                try:
                    return ctor(*args)
                except z3.z3types.Z3Exception as exc:
                    raise self._error(f"{type_name}.{fn_name}: Z3 error: {exc}", type_tok)

        ctors = [sort.constructor(i).name() for i in range(num_ctors)]
        raise self._error(
            f"{type_name}.{fn_name!r}: unknown function. "
            f"Available constructors: {ctors}, "
            f"recognizers: {['is_' + c for c in ctors]}",
            type_tok
        )

    def _scan_to_comma_or_close(self) -> int:
        """Return index of the next ',' or ')' token at nesting depth 0.

        Starts scanning from self.pos.  Parentheses and square brackets both
        contribute to depth so that nested calls and index expressions are
        skipped correctly.
        """
        depth = 0
        pos = self.pos
        while True:
            tok = self.tokens[pos]
            if tok.kind == "EOF":
                raise self._error("Unterminated expression inside seq operation", tok)
            if tok.kind == "PAREN":
                if tok.value == "(":
                    depth += 1
                elif tok.value == ")":
                    if depth == 0:
                        return pos
                    depth -= 1
            elif tok.kind == "BRACKET":
                if tok.value == "[":
                    depth += 1
                elif tok.value == "]":
                    if depth == 0:
                        return pos  # malformed, but stop here
                    depth -= 1
            elif tok.kind == "OP" and tok.value == "," and depth == 0:
                return pos
            pos += 1

    def _parse_seq_builtin(self, fn: str) -> z3.ExprRef:
        """Parse a seq_* call body (called after '(' is consumed)."""

        def comma() -> None:
            self.expect("OP", ",")

        def close() -> None:
            self.expect("PAREN", ")")

        # ---- non-higher-order ops ----

        if fn == "seq_len":
            s = self.parse_expr(); close()
            return z3.Length(s)

        if fn == "seq_at":
            s = self.parse_expr(); comma()
            i = self.parse_expr(); close()
            return s.at(i)

        if fn == "seq_extract":
            s = self.parse_expr(); comma()
            offset = self.parse_expr(); comma()
            length = self.parse_expr(); close()
            return z3.SubSeq(s, offset, length)

        if fn == "seq_indexof":
            s = self.parse_expr(); comma()
            sub = self.parse_expr(); comma()
            offset = self.parse_expr(); close()
            return z3.IndexOf(s, sub, offset)

        if fn == "seq_contains":
            s = self.parse_expr(); comma()
            sub = self.parse_expr(); close()
            return z3.Contains(s, sub)

        if fn == "seq_prefixof":
            pre = self.parse_expr(); comma()
            s = self.parse_expr(); close()
            return z3.PrefixOf(pre, s)

        if fn == "seq_suffixof":
            suf = self.parse_expr(); comma()
            s = self.parse_expr(); close()
            return z3.SuffixOf(suf, s)

        if fn == "seq_replace":
            s = self.parse_expr(); comma()
            src = self.parse_expr(); comma()
            dst = self.parse_expr(); close()
            return z3.Replace(s, src, dst)

        # ---- higher-order ops ----
        # Parse binder names first (as raw identifiers), then delegate to
        # _parse_seq_hof_body which scans ahead to resolve binder sorts from
        # the sequence/init arguments that appear later in the source text.

        if fn == "seq_map":
            x = self.expect("ID").value
            self.expect("OP", "->")
            return self._parse_seq_hof_body(fn, [x])

        if fn == "seq_mapi":
            i = self.expect("ID").value; comma()
            x = self.expect("ID").value
            self.expect("OP", "->")
            return self._parse_seq_hof_body(fn, [i, x])

        if fn == "seq_fold_left":
            acc = self.expect("ID").value; comma()
            x = self.expect("ID").value
            self.expect("OP", "->")
            return self._parse_seq_hof_body(fn, [acc, x])

        if fn == "seq_fold_lefti":
            i = self.expect("ID").value; comma()
            acc = self.expect("ID").value; comma()
            x = self.expect("ID").value
            self.expect("OP", "->")
            return self._parse_seq_hof_body(fn, [i, acc, x])

        if fn in ("seq_all", "seq_any", "seq_count"):
            x = self.expect("ID").value
            self.expect("OP", "->")
            return self._parse_seq_hof_body(fn, [x])

        raise self._error(f"Unknown seq builtin: {fn!r}")

    def _parse_seq_hof_body(self, fn: str, binder_names: list[str]) -> z3.ExprRef:
        """Parse body + remaining args for a higher-order seq operation.

        Called with self.pos pointing at the start of the body expression,
        after all binder names and ``->`` have been consumed.

        Strategy: scan past the body to parse the sequence (and init, for
        folds) first — this gives us the binder sorts.  Then re-parse the
        body with an augmented env that maps each binder name to its sort.
        """
        body_start = self.pos

        # Locate end of body (first top-level comma).
        comma_pos = self._scan_to_comma_or_close()
        if self.tokens[comma_pos].value != ",":
            raise self._error(f"{fn}: expected ',' after body expression", self.tokens[comma_pos])

        # Skip past body and parse the remaining positional args.
        self.pos = comma_pos + 1
        is_fold = fn in ("seq_fold_left", "seq_fold_lefti")
        is_quantifier = fn in ("seq_all", "seq_any", "seq_count")
        if is_fold:
            init = self.parse_expr()
            self.expect("OP", ",")
            s = self.parse_expr()
        else:
            init = None
            s = self.parse_expr()
        self.expect("PAREN", ")")
        end_pos = self.pos

        # Resolve binder sorts.
        if s.sort().kind() != z3.Z3_SEQ_SORT:
            raise self._error(
                f"{fn}: last argument must be a sequence (list), got type {s.sort()}.\n"
                f"Fix: pass a list variable or make_seq(...) expression as the last argument."
            )
        elem_sort = s.sort().basis()

        if fn in ("seq_map", "seq_all", "seq_any", "seq_count"):
            (x_name,) = binder_names
            binder_env = {x_name: elem_sort}
            binder_vars = [z3.Const(x_name, elem_sort)]

        elif fn == "seq_mapi":
            i_name, x_name = binder_names
            binder_env = {i_name: z3.IntSort(), x_name: elem_sort}
            binder_vars = [z3.Const(i_name, z3.IntSort()), z3.Const(x_name, elem_sort)]

        elif fn == "seq_fold_left":
            acc_name, x_name = binder_names
            acc_sort = init.sort()
            binder_env = {acc_name: acc_sort, x_name: elem_sort}
            binder_vars = [z3.Const(acc_name, acc_sort), z3.Const(x_name, elem_sort)]

        elif fn == "seq_fold_lefti":
            i_name, acc_name, x_name = binder_names
            acc_sort = init.sort()
            binder_env = {
                i_name: z3.IntSort(),
                acc_name: acc_sort,
                x_name: elem_sort,
            }
            binder_vars = [
                z3.Const(i_name, z3.IntSort()),
                z3.Const(acc_name, acc_sort),
                z3.Const(x_name, elem_sort),
            ]

        else:
            raise self._error(f"Unhandled HOF: {fn!r}")

        # Re-parse body with binders in scope.
        saved_env = self.env
        self.env = {**self.env, **binder_env}
        self.pos = body_start
        body = self.parse_expr()
        self.env = saved_env
        self.pos = end_pos

        # seq_all / seq_any / seq_count: desugar to a fold
        if is_quantifier:
            if fn == "seq_all":
                acc_var = z3.FreshConst(z3.BoolSort(), prefix="qacc")
                fold_body = z3.And(acc_var, body)
                fold_init = z3.BoolVal(True)
            elif fn == "seq_any":
                acc_var = z3.FreshConst(z3.BoolSort(), prefix="qacc")
                fold_body = z3.Or(acc_var, body)
                fold_init = z3.BoolVal(False)
            else:  # seq_count
                acc_var = z3.FreshConst(z3.IntSort(), prefix="cacc")
                fold_body = z3.If(body, acc_var + 1, acc_var)
                fold_init = z3.IntVal(0)
            fold_lam = z3.Lambda([acc_var] + binder_vars, fold_body)
            return z3.SeqFoldLeft(fold_lam, fold_init, s)

        lam = z3.Lambda(binder_vars, body)
        if fn == "seq_map":
            return z3.SeqMap(lam, s)
        if fn == "seq_mapi":
            return z3.SeqMapI(lam, s)
        if fn == "seq_fold_left":
            return z3.SeqFoldLeft(lam, init, s)
        # seq_fold_lefti
        return z3.SeqFoldLeftI(lam, init, s)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_expr(text: str, env: TypeEnv | None = None, sort_env: dict[str, z3.SortRef] | None = None) -> z3.ExprRef:
    """Parse a DSL expression string into a z3 expression.

    Parameters
    ----------
    text : str
        The expression string to parse.
    env : dict[str, z3.SortRef] | None
        Maps variable/parameter names to z3 sorts.
        ``'$__result__'`` maps to the contract return sort.
    sort_env : dict[str, z3.SortRef] | None
        Maps type-name strings to ``DatatypeSortRef`` instances.
        Required for ``Type.ctor(...)``, ``Type.is_ctor(...)``, and
        ``Type.accessor(...)`` expressions.
    """
    if env is None:
        env = {}
    if sort_env is None:
        sort_env = {}
    tokens = _tokenize(text)
    parser = _Parser(tokens, env, sort_env, source=text)
    result = parser.parse_expr()
    if parser.peek().kind != "EOF":
        raise parser._error(
            f"Unexpected trailing tokens: {parser.peek()}.\n"
            f"Fix: check for missing operators (AND, OR, ==, etc.) between expressions, "
            f"or extra closing parentheses/brackets."
        )
    return result