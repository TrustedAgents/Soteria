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
               | literal
               | variable
    literal  ::= INTEGER | FLOAT | STRING | "true" | "false"
    variable ::= "$__result__" | IDENTIFIER

``expr.field`` projects a named field out of a Z3 user-defined datatype
expression.  The sort of ``expr`` must be a ``z3.DatatypeSortRef``; the
field name must match one of the accessor names declared for constructor 0.

``expr[index]`` reads an element from an array or dictionary variable.

``make_seq(e1, e2, ...)`` constructs a Z3 sequence literal from one or more
expressions of the same sort.  The element sort is inferred from the first
argument.  The result has sort ``SeqSort(elem_sort)`` and is equivalent to
``Unit(e1) ++ Unit(e2) ++ ...``.  ``make_seq`` is reserved and may not be
used as a variable name.

The parser takes a type environment mapping names to z3 sorts.
"""

from __future__ import annotations

import re
import z3


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<STRING>'[^']*'|"[^"]*")     # string literals
      | (?P<FLOAT>\d+\.\d+)              # float before int
      | (?P<INT>\d+)                      # integer
      | (?P<OP>>=|<=|==|!=|>|<|\+|-|\*|/|%|,)  # operators
      | (?P<PAREN>[()])
      | (?P<BRACKET>[\[\]])               # square brackets
      | (?P<DOT>\.)                       # dot accessor
      | (?P<WORD>[A-Za-z_$][A-Za-z_0-9]*)  # identifiers and keywords
    )\s*
    """,
    re.VERBOSE,
)

_KEYWORDS = {"AND", "OR", "NOT", "true", "false"}


class IncompleteContextError(Exception):
    def __init__(self, msg: str):
        super().__init__(msg)
        self.msg = msg


class _Token:
    __slots__ = ("kind", "value")

    def __init__(self, kind: str, value: str) -> None:
        self.kind = kind
        self.value = value

    def __repr__(self) -> str:
        return f"Token({self.kind}, {self.value!r})"


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            raise SyntaxError(f"Unexpected character at position {pos}: {text[pos:]!r}")
        if m.group("STRING"):
            tokens.append(_Token("STRING", m.group("STRING")[1:-1]))
        elif m.group("FLOAT"):
            tokens.append(_Token("FLOAT", m.group("FLOAT")))
        elif m.group("INT"):
            tokens.append(_Token("INT", m.group("INT")))
        elif m.group("OP"):
            tokens.append(_Token("OP", m.group("OP")))
        elif m.group("PAREN"):
            tokens.append(_Token("PAREN", m.group("PAREN")))
        elif m.group("BRACKET"):
            tokens.append(_Token("BRACKET", m.group("BRACKET")))
        elif m.group("DOT"):
            tokens.append(_Token("DOT", "."))
        elif m.group("WORD"):
            w = m.group("WORD")
            if w in _KEYWORDS:
                tokens.append(_Token("KW", w))
            else:
                tokens.append(_Token("ID", w))
        pos = m.end()
    tokens.append(_Token("EOF", ""))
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
    def __init__(self, tokens: list[_Token], env: TypeEnv) -> None:
        self.tokens = tokens
        self.env = env
        self.pos = 0

    def peek(self) -> _Token:
        return self.tokens[self.pos]

    def advance(self) -> _Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, kind: str, value: str | None = None) -> _Token:
        tok = self.advance()
        if tok.kind != kind or (value is not None and tok.value != value):
            raise SyntaxError(f"Expected {kind} {value!r}, got {tok}")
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
            self.advance()
            operand = self.parse_not()
            return z3.Not(operand)
        return self.parse_cmp()

    def parse_cmp(self) -> z3.ExprRef:
        left = self.parse_add()
        tok = self.peek()
        if tok.kind == "OP" and tok.value in (">", "<", ">=", "<=", "==", "!="):
            op = self.advance().value
            right = self.parse_add()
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
        return left

    def parse_add(self) -> z3.ExprRef:
        left = self.parse_mul()
        while self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            op = self.advance().value
            right = self.parse_mul()
            if op == "+":
                if left.sort().kind() == z3.Z3_SEQ_SORT and right.sort().kind() == z3.Z3_SEQ_SORT:
                    left = z3.Concat(left, right)
                else:
                    left = left + right
            else:
                left = left - right
        return left

    def parse_mul(self) -> z3.ExprRef:
        left = self.parse_postfix()
        while self.peek().kind == "OP" and self.peek().value in ("*", "/", "%"):
            op = self.advance().value
            right = self.parse_postfix()
            if op == "*":
                left = left * right
            elif op == "/":
                left = left / right
            else:
                left = left % right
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
                print(f"Parsing index access: {node}[{idx}] with node sort {node.sort()}")
                if node.sort().kind() == z3.Z3_ARRAY_SORT:
                    node = z3.Select(node, idx)
                elif node.sort().kind() == z3.Z3_SEQ_SORT:
                    node = node[idx]
            # Field projection: expr.field
            elif tok.kind == "DOT":
                self.advance()
                field_tok = self.peek()
                if field_tok.kind != "ID":
                    raise SyntaxError(
                        f"Expected a field name after '.', got {field_tok!r}"
                    )
                self.advance()
                sort = node.sort()
                if not isinstance(sort, z3.DatatypeSortRef):
                    raise SyntaxError(
                        f"Dot access ({node}.{field_tok.value}) to requires a datatype sort, but {node} has type {sort!r}. "
                        "Declare the variable with a custom datatype type in the type environment."
                    )
                ctor_arity = sort.constructor(0).arity()
                found = False
                for i in range(ctor_arity):
                    acc = sort.accessor(0, i)
                    if acc.name() == field_tok.value:
                        node = acc(node)
                        found = True
                        break
                if not found:
                    available = [sort.accessor(0, i).name() for i in range(ctor_arity)]
                    raise SyntaxError(
                        f"Field {field_tok.value!r} not found in datatype {sort}. "
                        f"Available fields: {available}"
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
        if tok.kind == "KW" and tok.value == "true":
            self.advance()
            return z3.BoolVal(True)
        if tok.kind == "KW" and tok.value == "false":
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

        # make_seq(e1, e2, ...) — sequence literal
        if tok.kind == "ID" and tok.value == "make_seq":
            self.advance()
            self.expect("PAREN", "(")
            return self._parse_make_seq()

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
                raise IncompleteContextError(
                    f"Unknown variable: {name!r}. "
                    "Make sure it's included in the type environment with a z3 sort."
                )
            if sort.kind() == z3.Z3_ARRAY_SORT:
                return z3.Array(name, sort.domain(), sort.range())
            elif sort.kind() == z3.Z3_SEQ_SORT:
                return z3.Empty(sort)
            return z3.Const(name, sort)

        raise SyntaxError(f"Unexpected token: {tok}")

    def _parse_make_seq(self) -> z3.ExprRef:
        """make_seq(e1, e2, ...) — called after '(' consumed."""
        if self.peek().kind == "PAREN" and self.peek().value == ")":
            raise SyntaxError(
                "make_seq requires at least one element to infer the element sort"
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
                raise SyntaxError(
                    f"make_seq: all elements must have the same sort; "
                    f"expected {elem_sort}, got {e.sort()}"
                )
            result = z3.Concat(result, z3.Unit(e))
        return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_expr(text: str, env: TypeEnv | None = None) -> z3.ExprRef:
    """Parse a DSL expression string into a z3 expression.

    Parameters
    ----------
    text : str
        The expression string to parse.
    env : dict[str, z3.SortRef] | None
        Type environment mapping variable names to z3 sorts.
        '$__result__' maps to the contract result sort.
        Unknown variables default to IntSort.
    """
    if env is None:
        env = {}
    tokens = _tokenize(text)
    parser = _Parser(tokens, env)
    result = parser.parse_expr()
    if parser.peek().kind != "EOF":
        raise SyntaxError(f"Unexpected trailing tokens: {parser.peek()}")
    return result
