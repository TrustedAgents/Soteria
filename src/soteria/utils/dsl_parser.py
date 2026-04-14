"""Plan DSL text parser — parses plan source text into PlanDef structures."""
from __future__ import annotations

import re as _re
from typing import Any

from typing import TYPE_CHECKING

from soteria.utils.schemas import (
    ContractDef, ForeachDef, LLMEvalDef, LLMEvalOutputDef, ParamDef,
    PlanDef, SubPlanCallDef, ToolDef, TransitionDef,
)

if TYPE_CHECKING:
    from soteria.utils.registry import ToolRegistry, PlanRegistry
    from soteria.plan import Plan

# ---------------------------------------------------------------------------


def _strip_comments(text: str) -> str:
    """Remove ``#``-style line comments (respecting single-quoted strings)."""
    lines = []
    for line in text.splitlines():
        in_str = False
        for i, ch in enumerate(line):
            if ch == "'":
                in_str = not in_str
            elif ch == "#" and not in_str:
                line = line[:i]
                break
        lines.append(line)
    return "\n".join(lines)


def _find_matching_brace(text: str, start: int) -> int:
    """Return index of the ``}`` matching the ``{`` at *text[start]*.

    Skips ``hint`` lines entirely (they sit on a single line and may
    contain unescaped quotes/apostrophes that would confuse quote tracking).
    For other content, tracks ``'``/``"`` quoted strings so that braces
    inside string literals are ignored.
    """
    depth = 0
    str_char: str | None = None
    i = start
    while i < len(text):
        ch = text[i]
        # Skip hint lines entirely — they are single-line and may contain
        # apostrophes (e.g. "user's") that break quote tracking.
        if ch == '\n' or i == start:
            # Check if the next non-whitespace content is "hint "
            line_start = i + 1 if ch == '\n' else i
            rest = text[line_start:].lstrip()
            if rest.startswith("hint "):
                # Skip to end of line
                eol = text.find('\n', line_start)
                if eol == -1:
                    i = len(text)
                else:
                    i = eol
                continue
        if str_char is not None:
            if ch == str_char and (i == 0 or text[i - 1] != '\\'):
                str_char = None
        elif ch in ("'", '"'):
            str_char = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    line_no = text[:start].count("\n") + 1
    if str_char is not None:
        raise ValueError(
            f"Unterminated string (opened with {str_char!r}) "
            f"while matching '{{' at line {line_no}.\n"
            f"Fix: if a string contains an apostrophe (e.g. user's), "
            f"use double quotes: \"...user's...\""
        )
    raise ValueError(
        f"Unmatched '{{' at line {line_no} (depth {depth} at end of input).\n"
        f"Fix: ensure every '{{' has a matching '}}'. "
        f"Check for unclosed state blocks."
    )


def _split_call_args(text: str) -> list[str]:
    """Split a comma-separated argument list, respecting nested parens/brackets."""
    args: list[str] = []
    depth = 0
    current: list[str] = []
    in_str = False
    for ch in text:
        if ch == "'" :
            in_str = not in_str
            current.append(ch)
        elif in_str:
            current.append(ch)
        elif ch in ("(", "[", "{"):
            depth += 1
            current.append(ch)
        elif ch in (")", "]", "}"):
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    tail = "".join(current).strip()
    if tail:
        args.append(tail)
    return args


def _parse_call_line(line: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse ``tool(arg, ...) [returns $__result__]`` after the ``call`` keyword.

    Returns ``(tool_name, args_list)`` where each arg is
    ``{"var": name}`` for bare identifiers or ``{"literal": expr_str}``
    otherwise.
    """
    text = line.strip()
    # Strip optional 'returns ...' suffix
    ret_match = _re.search(r"\)\s+returns\s+", text)
    if ret_match:
        text = text[: ret_match.end() - len(ret_match.group(0)) + 1]  # keep the ')'

    if "(" not in text:
        raise ValueError(
            f"Expected 'tool_name(args)' in call statement, but no '(' found in: {text!r}"
        )
    paren_open = text.index("(")
    tool_name = text[:paren_open].strip()
    if ")" not in text:
        raise ValueError(
            f"Expected closing ')' in call statement: {text!r}"
        )
    paren_close = text.rindex(")")
    args_str = text[paren_open + 1 : paren_close].strip()

    args: list[dict[str, Any]] = []
    if args_str:
        for raw_arg in _split_call_args(args_str):
            raw_arg = raw_arg.strip()
            # A bare identifier (word chars only, no leading digit) → var reference
            if _re.fullmatch(r"[A-Za-z_]\w*", raw_arg):
                args.append({"var": raw_arg})
            else:
                args.append({"literal": raw_arg})
    return tool_name, args


def _parse_invoke_line(line: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse ``plan_name(arg1, arg2)`` from an invoke statement.

    Returns ``(plan_name, args_list)`` in the same format as
    :func:`_parse_call_line`.
    """
    return _parse_call_line(line)


def _parse_invoke_block(
    src: str,
    invoke_header: str,
    outcome_body: str,
) -> list[TransitionDef]:
    """Parse an invoke statement with ``accepted``/``halted`` outcome branches.

    *invoke_header* is the ``plan_name(args)`` part (after the ``invoke``
    keyword, before the ``{`` of the outcome block).

    Returns one :class:`TransitionDef` per outcome branch.
    """
    plan_name, args = _parse_invoke_line(invoke_header)
    action_name = f"__invoke__{plan_name}"
    sub_plan_call = SubPlanCallDef(plan_name=plan_name, args=args)

    transitions: list[TransitionDef] = []
    text = outcome_body
    pos = 0

    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break

        # Match ``accepted(out1, out2) => { ... }`` or ``halted => { ... }``
        m_accepted = _re.match(r"accepted\s*\(([^)]*)\)\s*=>", text[pos:])
        m_halted = _re.match(r"halted\s*=>", text[pos:])

        if m_accepted:
            outcome = "accepted"
            bindings_str = m_accepted.group(1).strip()
            output_bindings = [b.strip() for b in bindings_str.split(",") if b.strip()] if bindings_str else []
            pos += m_accepted.end()
        elif m_halted:
            outcome = "halted"
            output_bindings = []
            pos += m_halted.end()
        else:
            pos += 1
            continue

        # Skip whitespace to find '{'
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] != "{":
            raise ValueError(
                f"Expected '{{' after '{outcome} =>' in invoke block at state '{src}'"
            )
        close = _find_matching_brace(text, pos)
        branch_body = text[pos + 1 : close]
        pos = close + 1

        # Parse branch body for updates and goto
        update: dict[str, str] = {}
        dst: str | None = None
        for raw_line in branch_body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("goto "):
                dst = line[5:].strip()
            elif line.startswith("call "):
                raise ValueError(
                    f"'call' statements are not allowed inside invoke "
                    f"'{outcome}' branches at state '{src}'. "
                    f"Only variable updates and 'goto' are permitted. "
                    f"Move the tool call to a separate state that the "
                    f"'{outcome}' branch transitions to via 'goto'."
                )
            elif line.startswith("invoke "):
                raise ValueError(
                    f"'invoke' statements are not allowed inside invoke "
                    f"'{outcome}' branches at state '{src}'. "
                    f"Only variable updates and 'goto' are permitted. "
                    f"Move the invoke to a separate state that the "
                    f"'{outcome}' branch transitions to via 'goto'."
                )
            else:
                m = _re.match(r"^([A-Za-z_]\w*)\s*=(?!=)\s*(.+)$", line)
                if m:
                    update[m.group(1)] = m.group(2).strip()

        if dst is None:
            raise ValueError(
                f"'{outcome}' branch in invoke at state '{src}' is missing a 'goto' statement."
            )

        transitions.append(TransitionDef(
            src=src,
            dst=dst,
            action=action_name,
            args=args,
            guard=None,
            update=update,
            sub_plan_call=sub_plan_call,
            invoke_outcome=outcome,
            invoke_output_bindings=output_bindings if outcome == "accepted" else None,
        ))

    if not transitions:
        raise ValueError(
            f"invoke block at state '{src}' has no outcome branches. "
            f"Add 'accepted(...) => {{ ... }}' and/or 'halted => {{ ... }}'."
        )

    return transitions


def _parse_llm_eval_block(src: str, guard: str | None, body: str) -> TransitionDef:
    """Parse an llm_eval construct from a transition arm body.

    Syntax::

        llm_eval var: Type = infer(arg1, arg2, ...)
            [hint 'instruction text']
            ensures { φ }
            [retries N]
            [model 'model-name']
        goto next_state

    Multi-output::

        llm_eval (var1: Type1, var2: Type2) = infer(arg1, ...)
            ensures { φ }
        goto next_state
    """
    from soteria.utils.schemas import LLMEvalDef, LLMEvalOutputDef

    text = body.strip()

    # --- Extract the llm_eval header (everything before 'ensures') ----------
    # Find 'ensures' keyword at line start or after whitespace
    ensures_match = _re.search(r'\bensures\s*\{', text)
    if ensures_match is None:
        raise ValueError(
            f"llm_eval in state '{src}' is missing an 'ensures {{ ... }}' block.\n"
            f"Fix: every llm_eval must have an ensures clause specifying the postcondition."
        )

    header_text = text[:ensures_match.start()].strip()

    # Remove the 'llm_eval' prefix
    if header_text.startswith("llm_eval"):
        header_text = header_text[len("llm_eval"):].strip()

    # --- Parse outputs and infer args from header ---------------------------
    # Header is either:
    #   var: Type = infer(arg1, arg2, ...)
    #   (var1: Type1, var2: Type2) = infer(arg1, arg2, ...)
    eq_match = _re.search(r'\s*=\s*infer\s*\(', header_text)
    if eq_match is None:
        raise ValueError(
            f"llm_eval in state '{src}': expected '= infer(...)' after output declarations.\n"
            f"Got: {header_text!r}\n"
            f"Fix: use 'llm_eval var: Type = infer(arg1, arg2, ...)'."
        )

    outputs_text = header_text[:eq_match.start()].strip()
    # Find the closing ')' for infer(...)
    infer_paren_start = eq_match.end() - 1  # position of '(' in 'infer('
    # Count from the original text to find matching paren
    infer_abs_start = header_text.index("infer(") + len("infer(") - 1
    paren_depth = 1
    i = infer_abs_start + 1
    while i < len(header_text) and paren_depth > 0:
        if header_text[i] == '(':
            paren_depth += 1
        elif header_text[i] == ')':
            paren_depth -= 1
        i += 1
    args_text = header_text[infer_abs_start + 1 : i - 1].strip()

    # Parse output declarations
    outputs: list[LLMEvalOutputDef] = []
    if outputs_text.startswith("(") and outputs_text.endswith(")"):
        # Multi-output: (var1: Type1, var2: Type2)
        inner = outputs_text[1:-1].strip()
        for part in inner.split(","):
            part = part.strip()
            if ":" not in part:
                raise ValueError(
                    f"llm_eval output '{part}' must have a type annotation (e.g., 'var: Type')."
                )
            colon = part.index(":")
            oname = part[:colon].strip()
            otype = part[colon + 1:].strip()
            outputs.append(LLMEvalOutputDef(name=oname, type=otype))
    else:
        # Single output: var: Type
        if ":" not in outputs_text:
            raise ValueError(
                f"llm_eval output '{outputs_text}' must have a type annotation (e.g., 'var: Type')."
            )
        colon = outputs_text.index(":")
        oname = outputs_text[:colon].strip()
        otype = outputs_text[colon + 1:].strip()
        outputs.append(LLMEvalOutputDef(name=oname, type=otype))

    # Parse infer arguments
    arg_names: list[str] = []
    if args_text:
        for a in args_text.split(","):
            a = a.strip()
            if a:
                arg_names.append(a)

    # --- Parse ensures block ------------------------------------------------
    ensures_brace = text.index("{", ensures_match.start())
    ensures_close = _find_matching_brace(text, ensures_brace)
    ensures_str = text[ensures_brace + 1 : ensures_close].strip()

    # --- Parse optional trailing clauses (hint, retries, model, goto) -------
    rest = text[ensures_close + 1:]
    hint: str | None = None
    retries: int = 3
    model: str | None = None
    dst: str | None = None

    extra_updates: dict[str, str] = {}
    for raw_line in rest.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("hint "):
            # hint 'text' or hint "text"
            hint_val = line[5:].strip()
            if (hint_val.startswith("'") and hint_val.endswith("'")) or \
               (hint_val.startswith('"') and hint_val.endswith('"')):
                hint_val = hint_val[1:-1]
            hint = hint_val
        elif line.startswith("retries "):
            retries = int(line[8:].strip())
        elif line.startswith("model "):
            model_val = line[6:].strip()
            if (model_val.startswith("'") and model_val.endswith("'")) or \
               (model_val.startswith('"') and model_val.endswith('"')):
                model_val = model_val[1:-1]
            model = model_val
        elif line.startswith("goto "):
            dst = line[5:].strip()
        elif "=" in line and not line.startswith("="):
            # Variable update: var = expr
            eq_idx = line.index("=")
            lhs = line[:eq_idx].strip()
            rhs = line[eq_idx + 1:].strip()
            if lhs and rhs and lhs.isidentifier():
                extra_updates[lhs] = rhs

    # Check for hint BEFORE ensures (between header and ensures)
    pre_ensures = text[eq_match.end():ensures_match.start()].strip()
    # After the infer(...) closing paren and before ensures
    after_infer = text[text.index(")", eq_match.end()) + 1 : ensures_match.start()].strip()
    for raw_line in after_infer.splitlines():
        line = raw_line.strip()
        if line.startswith("hint "):
            hint_val = line[5:].strip()
            if (hint_val.startswith("'") and hint_val.endswith("'")) or \
               (hint_val.startswith('"') and hint_val.endswith('"')):
                hint_val = hint_val[1:-1]
            hint = hint_val

    if dst is None:
        raise ValueError(
            f"llm_eval in state '{src}' is missing a 'goto' statement.\n"
            f"Fix: every llm_eval block must end with 'goto <state_label>'."
        )

    if hint is None:
        raise ValueError(
            f"llm_eval in state '{src}' is missing a 'hint' clause.\n"
            f"Fix: add a hint describing what the LLM should compute, e.g.:\n"
            f"  hint 'Select the best flight from the search results based on price and availability'"
        )

    llm_eval_def = LLMEvalDef(
        outputs=outputs,
        args=arg_names,
        ensures=ensures_str,
        hint=hint,
        retries=retries,
        model=model,
    )

    # Build update: each output variable gets stored from $__result__,
    # then merge any extra updates from the body (e.g., payment_id = chosen).
    update: dict[str, str] = {}
    output_names = {o.name for o in outputs}
    if len(outputs) == 1:
        update[outputs[0].name] = "$__result__"
    else:
        for out in outputs:
            update[out.name] = f"$__result__._f_{out.name}"
    # Build substitution map: output name → $__result__ expression
    _out_subst: dict[str, str] = {}
    if len(outputs) == 1:
        _out_subst[outputs[0].name] = "$__result__"
    else:
        for out in outputs:
            _out_subst[out.name] = f"$__result__._f_{out.name}"
    # Rewrite extra update RHS: replace references to llm_eval output names
    # with the corresponding $__result__ expression, since the output var
    # is only materialized as $__result__ at compilation time.
    for lhs, rhs in extra_updates.items():
        rewritten = rhs
        for oname, replacement in _out_subst.items():
            # Replace whole-word occurrences of the output name
            import re as _re_mod
            rewritten = _re_mod.sub(
                rf'\b{_re_mod.escape(oname)}\b', replacement, rewritten
            )
        update[lhs] = rewritten

    return TransitionDef(
        src=src,
        dst=dst,
        action="$llm_eval",
        args=[{"var": a} for a in arg_names],
        guard=guard if guard else None,
        update=update,
        llm_eval_def=llm_eval_def,
    )


def _parse_foreach_block(src: str, guard: str | None, body: str) -> TransitionDef:
    """Parse a foreach construct from a transition arm body.

    Syntax::

        foreach <elem> in <list_expr> [when <elem_guard>] {
            call <tool>(<args>)
        }
        <result_var> = $__foreach_results__
        goto <next_state>
    """
    text = body.strip()

    # --- Match: foreach <elem> in <list_expr> [when <guard>] { ---
    m = _re.match(
        r"foreach\s+(\w+)\s+in\s+(.+?)(?:\s+when\s+(.+?))?\s*\{",
        text,
        _re.DOTALL,
    )
    if m is None:
        raise ValueError(
            f"foreach in state '{src}': could not parse header.\n"
            f"Fix: use 'foreach elem in list_expr [when guard] {{ call tool(...) }}'."
        )
    elem_var = m.group(1)
    list_expr = m.group(2).strip()
    elem_guard = m.group(3).strip() if m.group(3) else None

    # --- Find matching closing brace for the foreach body ---
    brace_start = m.end() - 1  # position of '{'
    brace_close = _find_matching_brace(text, brace_start)
    foreach_body = text[brace_start + 1 : brace_close].strip()

    # --- Parse body: must contain exactly one 'call' ---
    call_match = _re.search(r"^call\s+(.+)$", foreach_body, _re.MULTILINE)
    if call_match is None:
        raise ValueError(
            f"foreach in state '{src}': body must contain exactly one 'call' statement.\n"
            f"Got: {foreach_body!r}"
        )
    action, args = _parse_call_line(call_match.group(1).strip())

    # --- Parse rest (after foreach block): updates + goto ---
    rest = text[brace_close + 1 :].strip()
    dst: str | None = None
    update: dict[str, str] = {}
    result_var: str | None = None

    for raw_line in rest.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("goto "):
            dst = line[5:].strip()
        elif "=" in line and not line.startswith("="):
            eq_idx = line.index("=")
            # Check it's not == (comparison)
            if eq_idx + 1 < len(line) and line[eq_idx + 1] == "=":
                continue
            lhs = line[:eq_idx].strip()
            rhs = line[eq_idx + 1 :].strip()
            if rhs == "$__foreach_results__":
                result_var = lhs
            else:
                update[lhs] = rhs

    if dst is None:
        raise ValueError(
            f"foreach in state '{src}': missing 'goto' after foreach block.\n"
            f"Fix: add 'goto <state_label>' after the foreach block."
        )
    if result_var is None:
        raise ValueError(
            f"foreach in state '{src}': must assign $__foreach_results__ to a variable.\n"
            f"Fix: add '<var> = $__foreach_results__' after the foreach block."
        )

    foreach_def = ForeachDef(
        elem_var=elem_var,
        list_expr=list_expr,
        elem_guard=elem_guard,
        action=action,
        args=args,
        result_var=result_var,
    )

    return TransitionDef(
        src=src,
        dst=dst,
        action="$foreach",
        args=args,
        guard=guard,
        update=update,
        foreach_def=foreach_def,
    )


def _parse_transition_body(
    src: str,
    guard: str | None,
    body: str,
) -> TransitionDef | list[TransitionDef]:
    """Extract :class:`TransitionDef`(s) from one arm's body text.

    Returns a single ``TransitionDef`` for ``call``/``goto`` arms, or a
    list for ``invoke`` arms with outcome branches.
    """
    # --- Check for invoke-with-outcome-block syntax in the full body --------
    # This handles cases like ``{ invoke plan(args) { accepted => {...} } }``
    # where the invoke is wrapped inside a transition arm.
    text = body
    scan = 0
    while scan < len(text) and text[scan].isspace():
        scan += 1
    invoke_match = _re.match(r"invoke\s+", text[scan:])
    if invoke_match:
        invoke_start = scan + invoke_match.end()
        # Find the closing ')' of the argument list.
        paren_depth = 0
        found_paren = False
        header_end = invoke_start
        for i in range(invoke_start, len(text)):
            if text[i] == '(':
                paren_depth += 1
                found_paren = True
            elif text[i] == ')':
                paren_depth -= 1
                if paren_depth == 0 and found_paren:
                    header_end = i + 1
                    break
        invoke_header = text[invoke_start:header_end].strip()
        # Skip whitespace after header to check for outcome block '{'.
        peek = header_end
        while peek < len(text) and text[peek].isspace():
            peek += 1
        if peek < len(text) and text[peek] == "{":
            # Full form: invoke with outcome branches.
            close = _find_matching_brace(text, peek)
            outcome_body = text[peek + 1 : close]
            transitions = _parse_invoke_block(src, invoke_header, outcome_body)
            # Apply the outer guard (from the enclosing arm) to all branches.
            if guard:
                for t in transitions:
                    t.guard = guard
            return transitions
        # Otherwise fall through to line-by-line processing (shorthand invoke).

    # --- Check for llm_eval construct -----------------------------------------
    llm_eval_match = _re.match(r"llm_eval\s+", text[scan:])
    if llm_eval_match:
        return _parse_llm_eval_block(src, guard, body)

    # --- Check for foreach construct ------------------------------------------
    foreach_match = _re.match(r"foreach\s+", text[scan:])
    if foreach_match:
        return _parse_foreach_block(src, guard, body)

    # --- Line-by-line processing for simple transitions ---------------------
    action: str | None = None
    args: list[dict[str, Any]] = []
    update: dict[str, str] = {}
    dst: str | None = None
    # Sub-plan shorthand: ``invoke plan(args)`` without outcome block
    sub_plan_call: SubPlanCallDef | None = None

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("call "):
            action, args = _parse_call_line(line[5:])
        elif line.startswith("invoke "):
            # Shorthand form: ``invoke plan(args)`` (no outcome block)
            plan_name, invoke_args = _parse_invoke_line(line[7:])
            action = f"__invoke__{plan_name}"
            args = invoke_args
            sub_plan_call = SubPlanCallDef(plan_name=plan_name, args=invoke_args)
        elif line.startswith("goto "):
            dst = line[5:].strip()
        else:
            # Update assignment: ``var = expr``
            # Match first '=' that is not part of '==', '>=', '<=', '!='
            m = _re.match(r"^([A-Za-z_]\w*)\s*=(?!=)\s*(.+)$", line)
            if m:
                update[m.group(1)] = m.group(2).strip()

    if dst is None:
        body_preview = body.strip()[:80]
        raise ValueError(
            f"Transition arm in state '{src}' is missing a 'goto' statement.\n"
            f"Arm body: {body_preview!r}\n"
            f"Fix: every transition body must end with 'goto <state_label>'. "
            f"Add a goto to specify the next state. "
            f"Example: 'goto next_state' on its own line after 'call tool(...)' and any updates."
        )
    if action is None:
        action = "noop"

    return TransitionDef(
        src=src,
        dst=dst,
        action=action,
        args=args,
        guard=guard if guard else None,
        update=update,
        sub_plan_call=sub_plan_call,
        invoke_outcome="accepted" if sub_plan_call is not None else None,
    )


def _parse_state_block(
    state_name: str,
    body: str,
) -> list[TransitionDef]:
    """Parse a state block body into a list of :class:`TransitionDef`."""
    transitions: list[TransitionDef] = []
    pos = 0
    text = body

    while pos < len(text):
        # Skip whitespace
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break

        # Check for ``invoke plan_name(args) { ... }`` (with outcome block)
        invoke_match = _re.match(r"invoke\s+", text[pos:])
        if invoke_match:
            invoke_start = pos + invoke_match.end()
            # Find the opening '{' of the outcome block.
            # The invoke header is everything between 'invoke ' and the '{'.
            brace_search = invoke_start
            # We need to skip the plan_name(args) part first.
            # Find the ')' that closes the argument list, then look for '{'
            paren_depth = 0
            found_paren = False
            header_end = invoke_start
            for i in range(invoke_start, len(text)):
                if text[i] == '(':
                    paren_depth += 1
                    found_paren = True
                elif text[i] == ')':
                    paren_depth -= 1
                    if paren_depth == 0 and found_paren:
                        header_end = i + 1
                        break

            invoke_header = text[invoke_start:header_end].strip()

            # Skip whitespace after the header to check for outcome block '{'
            peek = header_end
            while peek < len(text) and text[peek].isspace():
                peek += 1

            if peek < len(text) and text[peek] == "{":
                # Full form: invoke with outcome branches
                close = _find_matching_brace(text, peek)
                outcome_body = text[peek + 1 : close]
                pos = close + 1
                transitions.extend(
                    _parse_invoke_block(state_name, invoke_header, outcome_body)
                )
                continue
            # Otherwise fall through — could be shorthand inside a { } arm

        if text[pos] == "{":
            # Unconditional arm
            close = _find_matching_brace(text, pos)
            arm_body = text[pos + 1 : close]
            pos = close + 1
            result = _parse_transition_body(state_name, None, arm_body)
            if isinstance(result, list):
                transitions.extend(result)
            else:
                transitions.append(result)
        else:
            # Guarded arm: ``guard_expr => { ... }``
            # Find the `` => `` delimiter (distinct from ``>=`` or ``<=``)
            arrow = text.find("=>", pos)
            if arrow == -1:
                # No guard arrow found — treat the remaining body as a single
                # unconditional transition (the LLM likely omitted the inner
                # braces that the DSL requires for unconditional arms).
                remaining = text[pos:].strip()
                if remaining:
                    result = _parse_transition_body(state_name, None, remaining)
                    if isinstance(result, list):
                        transitions.extend(result)
                    else:
                        transitions.append(result)
                break
            # Ensure this is really the arm arrow, not part of '>=' read backwards.
            # '=>' is '=' then '>'; '>=' is '>' then '='. So just check char before.
            guard_expr = text[pos:arrow].strip()
            pos = arrow + 2
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text) or text[pos] != "{":
                snippet = text[pos:pos+30].split("\n")[0] if pos < len(text) else "(end of block)"
                raise ValueError(
                    f"Expected '{{' after '=>' in state '{state_name}', got: {snippet!r}.\n"
                    f"Guard expression: {guard_expr!r}\n"
                    f"Fix: each guarded arm must be 'guard_expr => {{ ... }}'. "
                    f"Ensure the opening brace '{{' follows the '=>' arrow."
                )
            close = _find_matching_brace(text, pos)
            arm_body = text[pos + 1 : close]
            pos = close + 1
            result = _parse_transition_body(state_name, guard_expr, arm_body)
            if isinstance(result, list):
                transitions.extend(result)
            else:
                transitions.append(result)

    return transitions


def parse_plans(text: str) -> dict[str, PlanDef]:
    """Parse a multi-plan definition string into named :class:`PlanDef` objects.

    The input text contains one or more ``plan <name> { ... }`` blocks.
    Each block's body uses the same syntax as a single-plan string
    (inputs, outputs, vars, state blocks, accepting/halting declarations).

    Returns a dict mapping plan names to their :class:`PlanDef`.
    Raises :class:`ValueError` on duplicate plan names.
    """
    stripped = _strip_comments(text)
    plans: dict[str, PlanDef] = {}
    pos = 0
    while pos < len(stripped):
        while pos < len(stripped) and stripped[pos].isspace():
            pos += 1
        if pos >= len(stripped):
            break
        m = _re.match(r"plan\s+([A-Za-z_]\w*)\s*\{", stripped[pos:])
        if not m:
            line_no = stripped[:pos].count("\n") + 1
            snippet = stripped[pos:pos+60].split("\n")[0]
            raise ValueError(
                f"Expected 'plan <name> {{' at line {line_no}, got: {snippet!r}.\n"
                f"Fix: every plan must start with 'plan <name> {{'. Check for typos, "
                f"missing 'plan' keyword, or unbalanced braces from a previous block."
            )
        name = m.group(1)
        if name in plans:
            raise ValueError(f"Duplicate plan name: '{name}'")
        brace_pos = pos + m.end() - 1  # position of the '{'
        try:
            close = _find_matching_brace(stripped, brace_pos)
        except ValueError as exc:
            line_no = stripped[:brace_pos].count("\n") + 1
            raise ValueError(
                f"Unmatched '{{' for plan '{name}' starting at line {line_no}.\n"
                f"Detail: {exc}\n"
                f"Fix: ensure every '{{' has a matching '}}'. "
                f"If a hint string contains an apostrophe, use double quotes."
            )
        body = stripped[brace_pos + 1 : close]
        pos = close + 1
        try:
            plans[name] = parse_plan(name, body)
        except (ValueError, KeyError, TypeError) as exc:
            raise type(exc)(
                f"Error in plan '{name}': {exc}"
            ) from exc
    return plans


def compile_plans(
    plan_defs: dict[str, PlanDef],
    tool_registry: ToolRegistry,
    plan_registry: PlanRegistry,
    is_built_in: bool = False,
    dsl_source: str = "",
) -> dict[str, 'Plan']:
    """Compile multiple named plans with dependency resolution.

    Plans are compiled in topological order of their ``uses`` dependencies.
    Each compiled plan is registered in a shared :class:`PlanRegistry` so
    that later plans can invoke earlier ones.  Recursive dependencies
    (cycles) are rejected.

    Returns ``plans_dict`` where *plans_dict* maps
    plan names to compiled :class:`Plan` objects.
    """
    # --- build dependency graph and topological sort -------------------------
    from soteria.utils.compile import compile_plan
    order = _topo_sort_plans(plan_defs, plan_registry)
    compiled: dict[str, 'Plan'] = {}

    for name in order:
        pdef = plan_defs[name]
        try:
            plan = compile_plan(pdef, tool_registry, plan_registry=plan_registry)
            compiled[name] = plan
            # Only register plans that declare outputs (i.e. can be invoked as sub-plans).
            if pdef.outputs:
                plan_registry.register(name, plan, pre_defined=is_built_in, dsl_source=dsl_source)
        except Exception as exc:
            exc.add_note(f"Error compiling plan '{name}'")
            raise

    return compiled


def _topo_sort_plans(plan_defs: dict[str, PlanDef], plan_registry: PlanRegistry) -> list[str]:
    """Return plan names in topological order (dependencies first).

    Raises :class:`ValueError` on cycles or missing dependencies.
    """
    # Validate that all uses references exist
    for name, pdef in plan_defs.items():
        for dep in pdef.uses:
            if dep not in plan_defs and not plan_registry.has(dep):
                raise ValueError(
                    f"Plan '{name}' uses '{dep}', which is not defined; available plans: {list(plan_defs.keys()) + list(plan_registry._plans.keys())}"
                )

    # Kahn's algorithm
    in_degree: dict[str, int] = {n: 0 for n in plan_defs}
    dependents: dict[str, list[str]] = {n: [] for n in plan_defs}
    for name, pdef in plan_defs.items():
        for dep in pdef.uses:
            if dep not in plan_defs:
                continue  # dependency is pre-registered, not part of this graph
            in_degree[name] += 1
            dependents[dep].append(name)

    queue = [n for n, d in in_degree.items() if d == 0]
    order: list[str] = []
    while queue:
        n = queue.pop(0)
        order.append(n)
        for dep in dependents[n]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(order) != len(plan_defs):
        remaining = set(plan_defs) - set(order)
        raise ValueError(
            f"Cyclic dependency among plans: {remaining}. "
            f"Recursive plans are not allowed."
        )
    return order


def parse_plan(name: str, text: str) -> PlanDef:
    """Extract a :class:`PlanDef` from a plan written in the Soteria DSL.

    All expression strings (guards, updates, arguments, initial values)
    are kept as raw strings — :func:`compile_plan` handles parsing them.
    """
    src = text
    text = _strip_comments(text)

    variables: dict[str, str] = {}
    initial_ctx: dict[str, Any] = {}
    input_names: list[str] = []
    requires: list[str] = []
    ensures: list[str] = []
    accepting: list[str] = []
    halting: list[str] = []
    transitions: list[TransitionDef] = []
    state_order: list[str] = []  # tracks declaration order
    uses: list[str] = []
    outputs: dict[str, str] = {}

    def _register_state(label: str) -> None:
        if label not in state_order:
            state_order.append(label)

    pos = 0
    while pos < len(text):
        # Skip whitespace
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break

        # --- ``uses name1, name2`` declaration (line-level, no block) ---
        if text[pos:].startswith("uses ") or text[pos:].startswith("uses\t"):
            eol = text.find("\n", pos)
            if eol == -1:
                eol = len(text)
            rest = text[pos + 5 : eol].strip()
            uses.extend(n.strip() for n in rest.split(",") if n.strip())
            pos = eol
            continue

        # --- terminal declarations: ``accepting <label>`` / ``halting <label>`` ---
        for keyword, target_list in [("accepting", accepting), ("halting", halting)]:
            if text[pos:].startswith(keyword) and (
                pos + len(keyword) < len(text) and text[pos + len(keyword)].isspace()
            ):
                rest_start = pos + len(keyword)
                eol = text.find("\n", rest_start)
                if eol == -1:
                    eol = len(text)
                label = text[rest_start:eol].strip()
                # Ensure this is not followed by '{' (which would be a state block
                # named e.g. "accepting_state").
                peek = eol
                while peek < len(text) and text[peek].isspace():
                    peek += 1
                if peek < len(text) and text[peek] == "{":
                    break  # not a terminal declaration — fall through to block parsing
                if label:
                    target_list.append(label)
                    _register_state(label)
                pos = eol
                break
        else:
            # --- block: ``block_name { ... }`` ---
            m = _re.match(r"([A-Za-z_]\w*)", text[pos:])
            if not m:
                # Non-identifier character at current position
                snippet = text[pos:pos+30].split("\n")[0]
                raise ValueError(
                    f"Unexpected character at position {pos}: {snippet!r}.\n"
                    f"Fix: expected a block name (state, inputs, vars, outputs) or "
                    f"a terminal declaration (accepting, halting). Remove stray characters."
                )
            block_name = m.group(1)
            after_name = pos + m.end()
            # Skip whitespace to find '{'
            brace_pos = after_name
            while brace_pos < len(text) and text[brace_pos].isspace():
                brace_pos += 1
            if brace_pos >= len(text) or text[brace_pos] != "{":
                snippet = text[pos:brace_pos+10].split("\n")[0]
                raise ValueError(
                    f"Expected '{{' after identifier '{block_name}' at position {pos}, got: {snippet!r}.\n"
                    f"Fix: if '{block_name}' is a state, it must be followed by '{{ ... }}'. "
                    f"If it is a terminal state, use 'accepting {block_name}' or 'halting {block_name}' "
                    f"on its own line (no braces)."
                )
            close = _find_matching_brace(text, brace_pos)
            body = text[brace_pos + 1 : close]
            pos = close + 1

            if block_name == "inputs":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    # ``name: type [= expr]``
                    if ":" not in line:
                        raise ValueError(
                            f"Expected 'name: type' in inputs block, but no ':' found in: {line!r}"
                        )
                    colon = line.index(":")
                    var_name = line[:colon].strip()
                    rest = line[colon + 1 :]
                    eq_match = _re.search(r"\s*=\s*", rest)
                    if eq_match is None:
                        # Type-only declaration (sub-plan input, no concrete value)
                        type_str = rest.strip()
                        variables[var_name] = type_str
                    else:
                        type_str = rest[: eq_match.start()].strip()
                        expr_str = rest[eq_match.end() :].strip()
                        variables[var_name] = type_str
                        initial_ctx[var_name] = expr_str
                    input_names.append(var_name)
            elif block_name == "requires":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    requires.append(line)
            elif block_name == "ensures":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    ensures.append(line)
            elif block_name == "vars":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    # ``name: type``
                    if ":" not in line:
                        raise ValueError(
                            f"Expected 'name: type' in vars block, but no ':' found in: {line!r}"
                        )
                    colon = line.index(":")
                    var_name = line[:colon].strip()
                    type_str = line[colon + 1 :].strip()
                    variables[var_name] = type_str
            elif block_name == "outputs":
                for line in body.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    # ``name: type``
                    if ":" not in line:
                        raise ValueError(
                            f"Expected 'name: type' in outputs block, but no ':' found in: {line!r}"
                        )
                    colon = line.index(":")
                    var_name = line[:colon].strip()
                    type_str = line[colon + 1 :].strip()
                    outputs[var_name] = type_str
                    # Output variables are also plan variables
                    variables[var_name] = type_str
            else:
                # State block
                _register_state(block_name)
                try:
                    for tdef in _parse_state_block(block_name, body):
                        _register_state(tdef.dst)
                        transitions.append(tdef)
                except ValueError as exc:
                    raise ValueError(
                        f"In state '{block_name}': {exc}"
                    ) from exc

    initial_state = state_order[0] if state_order else ""

    return PlanDef(
        name=name,
        states=state_order,
        initial_state=initial_state,
        accepting=accepting,
        halting=halting,
        variables=variables,
        transitions=transitions,
        initial_ctx=initial_ctx,
        input_names=input_names,
        requires=requires,
        ensures=ensures,
        uses=uses,
        outputs=outputs,
        source=src,
    )
