"""Dafny verification driver.

Invokes ``dafny verify`` on generated ``.dfy`` files and parses the
output to produce structured verification results.  Error messages are
extracted from inline ``// @vc{...}`` JSON comments placed by the emitter.

The Dafny executable path and extra CLI arguments are read from
``.soteria/settings.json`` via :func:`soteria.settings.load_dafny_config`.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger


@dataclass
class VerificationError:
    """A single verification error from the Dafny backend."""
    msg: str
    spec: str = "Unknown"
    fix: str = ""
    line: int = 0
    state: str = ""
    action: str = ""


@dataclass
class DafnyResult:
    """Result of running ``dafny verify``."""
    passed: bool
    errors: list[VerificationError] = field(default_factory=list)
    raw_output: str = ""
    dfy_source: str = ""
    duration_s: float = 0.0


def run_dafny_verify(
    dfy_content: str,
    timeout_sec: int = 60,
    dafny_path: str | None = None,
    extra_args: list[str] | None = None,
) -> DafnyResult:
    """Write .dfy to temp file, invoke ``dafny verify``, parse output.

    Parameters
    ----------
    dfy_content : str
        Complete Dafny source code.
    timeout_sec : int
        Subprocess timeout in seconds.
    dafny_path : str | None
        Path to the Dafny executable.  When ``None``, loaded from
        ``.soteria/settings.json`` (falls back to ``"dafny"`` on PATH).
    extra_args : list[str] | None
        Additional CLI arguments for Dafny.  When ``None``, loaded from
        ``.soteria/settings.json``.

    Returns
    -------
    DafnyResult
        Structured verification result.
    """
    from soteria.settings import load_dafny_config
    from soteria.utils.telemetry import Timer

    cfg = load_dafny_config()
    dafny_bin = dafny_path or cfg.dafny_path
    cli_args = extra_args if extra_args is not None else cfg.arguments

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".dfy", delete=False, prefix="soteria_vc_"
    ) as f:
        f.write(dfy_content)
        dfy_file = Path(f.name)

    cmd = [dafny_bin, "verify", "--allow-warnings", *cli_args, str(dfy_file)]
    logger.debug(f"[Dafny] Running: {' '.join(cmd)}")

    # Build a clean environment for the Dafny subprocess.
    # Dafny is a .NET application that requires system glibc. When the parent
    # Python process runs with a custom LD_LIBRARY_PATH (e.g. nix store libs
    # for z3), the Dafny binary fails with glibc symbol lookup errors.
    # Clear LD_LIBRARY_PATH so Dafny uses the system linker paths instead.
    dafny_env = os.environ.copy()
    dafny_env.pop("LD_LIBRARY_PATH", None)
    # Ensure DOTNET_ROOT is set so the .NET runtime can be found.
    if "DOTNET_ROOT" not in dafny_env:
        home = dafny_env.get("HOME", os.path.expanduser("~"))
        dotnet_root = os.path.join(home, ".dotnet")
        if os.path.isdir(dotnet_root):
            dafny_env["DOTNET_ROOT"] = dotnet_root

    timer = Timer()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=dafny_env,
        )
        timer.stop()
        raw_output = proc.stdout + proc.stderr
        errors = _parse_dafny_errors(dfy_content, raw_output)
        passed = proc.returncode == 0 and len(errors) == 0

        if not passed and not errors:
            # Dafny failed but the error regex matched nothing.
            # Detect binary startup failures (GLIBC mismatch, permission error, etc.)
            # — these are environment issues, not plan issues.
            startup_error = _detect_startup_error(raw_output, proc.returncode)
            if startup_error:
                logger.warning(f"[Dafny] Startup failure: {startup_error}")
                return DafnyResult(
                    passed=False,
                    errors=[VerificationError(
                        msg=startup_error,
                        spec="DafnyStartupError",
                        fix="Dafny cannot run in this environment.",
                    )],
                    raw_output=raw_output,
                    dfy_source=dfy_content,
                )
            # Other unstructured failure — surface raw output so callers can diagnose.
            logger.warning(f"[Dafny] Verification failed (rc={proc.returncode}) with no structured errors.\nRaw output:\n{raw_output[:4000]}")
            errors = [VerificationError(
                msg=f"Dafny verification failed (exit {proc.returncode}). Raw output: {raw_output[:1200].strip()}",
                spec="DafnyVerificationFailed",
                fix=(
                    "Dafny reported a verification failure that could not be mapped to a specific plan "
                    "location. This may indicate:\n"
                    "1. A cyclic plan (loops are not supported by the Dafny backend — use the z3 backend instead).\n"
                    "2. A plan feature not yet supported by the Dafny emitter.\n"
                    "Try simplifying the plan or removing loops."
                ),
            )]

        return DafnyResult(
            passed=passed,
            errors=errors,
            raw_output=raw_output,
            dfy_source=dfy_content,
            duration_s=timer.elapsed,
        )

    except FileNotFoundError:
        timer.stop()
        return DafnyResult(
            passed=False,
            errors=[VerificationError(
                msg=(
                    f"Dafny executable not found at '{dafny_bin}'. "
                    "Install Dafny 4+ and set 'dafny_config.dafny_path' "
                    "in .soteria/settings.json."
                ),
                spec="DafnyNotFound",
                fix=(
                    "Install Dafny (https://github.com/dafny-lang/dafny/releases) "
                    "and configure its path in .soteria/settings.json:\n"
                    '  "dafny_config": { "dafny_path": "/path/to/dafny" }'
                ),
            )],
            raw_output="",
            dfy_source=dfy_content,
            duration_s=timer.elapsed,
        )

    except subprocess.TimeoutExpired:
        timer.stop()
        return DafnyResult(
            passed=False,
            errors=[VerificationError(
                msg=f"Dafny verification timed out after {timeout_sec}s.",
                spec="Timeout",
                fix=(
                    "The plan may be too complex for verification. Try:\n"
                    "1. Wrap groups of related operations in sub-plans.\n"
                    "2. Reduce the number of variables carried between states.\n"
                    "3. Ensure values passed to tool calls are directly derived "
                    "from prior tool outputs."
                ),
            )],
            raw_output="",
            dfy_source=dfy_content,
            duration_s=timer.elapsed,
        )

    finally:
        dfy_file.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

_STARTUP_ERROR_PATTERNS = re.compile(
    r"version `GLIBC_|No such file or directory|Permission denied|"
    r"cannot execute|Exec format error|bad ELF interpreter|"
    r"not found.*required by|cannot open shared object",
    re.IGNORECASE,
)


def _detect_startup_error(raw_output: str, returncode: int) -> str | None:
    """Return a short description if the Dafny binary failed to start, else None."""
    m = _STARTUP_ERROR_PATTERNS.search(raw_output)
    if m:
        # First line of output usually has the informative message
        first_line = raw_output.strip().splitlines()[0] if raw_output.strip() else ""
        return first_line or f"Dafny startup failure (exit {returncode})"
    return None


_ERROR_PATTERN = re.compile(
    r"(?P<prefix>.*?)[\(:](?P<line>\d+)[,:](?P<col>\d+)\)?[:\s]+[Ee]rror(?::?\s*(?P<detail>.*))?",
)

_TRANSLATION_ERROR_PATTERNS = (
    "unresolved identifier",
    "does not exist in datatype",
    "member .* does not exist",
    "type mismatch",
    "undeclared",
    "cannot declare identifier",
    "not a type",
    "resolution/type error",
    "invalid UnaryExpression",
    "wrong number of",
    "not a function",
)

_TRANSLATION_ERROR_RE = re.compile(
    "|".join(_TRANSLATION_ERROR_PATTERNS), re.IGNORECASE
)


def _is_translation_error(dafny_detail: str) -> bool:
    """Check if a Dafny error message indicates a translation bug."""
    return bool(dafny_detail and _TRANSLATION_ERROR_RE.search(dafny_detail))


def _parse_dafny_errors(dfy_source: str, dafny_output: str) -> list[VerificationError]:
    """Parse Dafny output and extract errors with @vc metadata.

    Errors whose source line carries an ``@vc{...}`` annotation are mapped
    to structured :class:`VerificationError` instances.  Errors *without*
    an annotation are collected as ``DafnyTranslationError`` — these
    indicate a bug in the emitter and should be surfaced loudly.
    """
    lines = dfy_source.splitlines()
    errors: list[VerificationError] = []
    seen_lines: set[int] = set()

    for match in _ERROR_PATTERN.finditer(dafny_output):
        lineno = int(match.group("line")) - 1  # 0-indexed
        if lineno in seen_lines:
            continue
        seen_lines.add(lineno)

        dafny_detail = (match.group("detail") or "").strip()

        if 0 <= lineno < len(lines):
            line = lines[lineno]

            # Detect resolution/type errors that indicate emitter bugs,
            # regardless of whether the line has a @vc annotation.
            if _is_translation_error(dafny_detail):
                src_snippet = line.strip()[:120]
                errors.append(VerificationError(
                    msg=(
                        f"Dafny translation error at line {lineno + 1}: "
                        f"{dafny_detail}  |  src: {src_snippet}"
                    ),
                    spec="DafnyTranslationError",
                    fix=(
                        "This error indicates the Dafny emitter produced "
                        "code that Dafny cannot resolve or type-check. "
                        "This is a bug in the Dafny backend."
                    ),
                    line=lineno + 1,
                ))
                continue

            # Index-out-of-range errors are legitimate verification
            # failures (plan indexes a list without proving bounds),
            # not emitter bugs.  Classify with an actionable fix.
            if dafny_detail and "index out of range" in dafny_detail.lower():
                src_snippet = line.strip()[:120]
                errors.append(VerificationError(
                    msg=(
                        f"Index may be out of range at line {lineno + 1}: "
                        f"{src_snippet}"
                    ),
                    spec="IndexOutOfRange",
                    fix=(
                        f"A list/sequence index in the plan accesses an element "
                        f"without proving the list is non-empty. "
                        f"Expression: '{src_snippet}'\n"
                        f"Fix: add a guard state BEFORE the index access that "
                        f"checks the list length. For example, if accessing "
                        f"user.reservations[len(user.reservations)-1], add:\n"
                        f"  @state\n"
                        f"  def check_has_reservations():\n"
                        f"      if len(user.reservations) > 0:\n"
                        f"          goto(lookup_reservation)\n"
                        f"      else:\n"
                        f"          goto(not_found)\n"
                        f"Do NOT access list[len(list)-1] or list[-1] directly — "
                        f"always guard with len(list) > 0 first in a preceding state."
                    ),
                    line=lineno + 1,
                ))
                continue

            if dafny_detail and "element might not be in domain" in dafny_detail.lower():
                src_snippet = line.strip()[:120]
                errors.append(VerificationError(
                    msg=(
                        f"Map key may not exist at line {lineno + 1}: "
                        f"{src_snippet}"
                    ),
                    spec="MapKeyNotInDomain",
                    fix=(
                        f"A dictionary/map access in the plan may use a key "
                        f"that doesn't exist. The expression '{src_snippet}' "
                        f"accesses a map without proving the key is present. "
                        f"Fix: add a 'key in dict' guard INSIDE the lambda "
                        f"or expression that accesses the map. For example, "
                        f"in at_most/at_least lambdas, use:\n"
                        f"  at_most(lambda pm: pm.payment_id in <user>.payment_methods "
                        f"and <predicate>(<user>.payment_methods[pm.payment_id]), "
                        f"<payment_methods>, N)\n"
                        f"The 'in' guard must be inside the lambda — Dafny "
                        f"checks each ensures clause independently."
                    ),
                    line=lineno + 1,
                ))
                continue

            vc_match = re.search(r'// @vc(\{.*\})', line)
            if vc_match:
                try:
                    info = json.loads(vc_match.group(1))
                    errors.append(VerificationError(
                        msg=info.get("msg", f"Dafny error at line {lineno + 1}"),
                        spec=info.get("spec", "Unknown"),
                        fix=info.get("fix", ""),
                        line=lineno + 1,
                        state=info.get("state", ""),
                        action=info.get("action", ""),
                    ))
                except json.JSONDecodeError:
                    errors.append(VerificationError(
                        msg=f"Dafny error at line {lineno + 1} (malformed @vc annotation)",
                        spec="Unknown",
                        line=lineno + 1,
                    ))
            else:
                # No @vc annotation → likely a translation bug in the emitter.
                src_snippet = line.strip()[:120]
                errors.append(VerificationError(
                    msg=(
                        f"Dafny translation error at line {lineno + 1}: "
                        f"{dafny_detail or '(no detail)'}  |  src: {src_snippet}"
                    ),
                    spec="DafnyTranslationError",
                    fix=(
                        "This error has no @vc annotation, which means the "
                        "Dafny emitter produced code that Dafny cannot verify "
                        "or resolve. This is a bug in the Dafny backend."
                    ),
                    line=lineno + 1,
                ))
        else:
            errors.append(VerificationError(
                msg=(
                    f"Dafny error at line {lineno + 1} (out of source range): "
                    f"{dafny_detail or '(no detail)'}"
                ),
                spec="DafnyTranslationError",
                line=lineno + 1,
            ))

    # Check for timeout in output even without explicit error lines
    if not errors and ("timed out" in dafny_output.lower() or "timeout" in dafny_output.lower()):
        errors.append(VerificationError(
            msg="Dafny solver timed out during verification.",
            spec="Timeout",
            fix=(
                "The plan may be too complex. Try wrapping operations in "
                "sub-plans or reducing variables between states."
            ),
        ))

    return errors
