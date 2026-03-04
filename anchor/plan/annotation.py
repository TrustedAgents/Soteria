"""
Annotation system and approval oracle.

Ann ::= Auto | Human | Judge(M') | Custom(h)  — Section 1.1 of the formalization.

InterventionPolicy : Q × Actions × Val* → Ann
ApprovalOracle     : Ann × Actions × Val* → Approved | Rejected(reason)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .transition import Val


# ---------------------------------------------------------------------------
# Approval result
# ---------------------------------------------------------------------------

class Approved:
    """The action is approved."""
    _instance: Approved | None = None

    def __new__(cls) -> Approved:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "Approved"


@dataclass(frozen=True)
class Rejected:
    """The action is rejected with a reason string."""
    reason: str

    def __repr__(self) -> str:
        return f"Rejected({self.reason!r})"


ApprovalResult = Approved | Rejected


# ---------------------------------------------------------------------------
# Annotation variants
# ---------------------------------------------------------------------------

class Auto:
    """Automatically approve — no human or model intervention required."""
    _instance: Auto | None = None

    def __new__(cls) -> Auto:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "Auto"


class Human:
    """Require human approval before executing the action."""
    _instance: Human | None = None

    def __new__(cls) -> Human:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "Human"


@dataclass(frozen=True)
class Judge:
    """
    Delegate approval to an LLM judge M'.

    model : (action: str, args: tuple[Val, ...]) → ApprovalResult
    """
    model: Callable[[str, tuple[Val, ...]], ApprovalResult]


@dataclass(frozen=True)
class Custom:
    """
    Delegate approval to a user-supplied oracle h.

    oracle : (action: str, args: tuple[Val, ...]) → ApprovalResult
    """
    oracle: Callable[[str, tuple[Val, ...]], ApprovalResult]


Ann = Auto | Human | Judge | Custom


# ---------------------------------------------------------------------------
# Intervention policy
# ---------------------------------------------------------------------------

# α : L × Actions × Val* → Ann
InterventionPolicy = Callable[[str, str, tuple[Val, ...]], Ann]


# ---------------------------------------------------------------------------
# Approval oracle
# ---------------------------------------------------------------------------

def approve(
    ann: Ann,
    action: str,
    args: tuple[Val, ...],
) -> ApprovalResult:
    """
    Approve(ann, f, V̄) — dispatches on the annotation type:

      Auto       → Approved immediately
      Human      → delegates to a blocking human prompt (raises NotImplementedError
                   by default; callers should replace this with their own UI)
      Judge(M')  → calls M'(action, args)
      Custom(h)  → calls h(action, args)
    """
    if isinstance(ann, Auto):
        return Approved()
    if isinstance(ann, Human):
        return _human_approve(action, args)
    if isinstance(ann, Judge):
        return ann.model(action, args)
    if isinstance(ann, Custom):
        return ann.oracle(action, args)
    raise TypeError(f"Unknown annotation type: {type(ann)!r}")


def _human_approve(action: str, args: tuple[Val, ...]) -> ApprovalResult:
    """
    Default blocking human-approval implementation.

    Prompts on stdout/stdin.  Replace or monkey-patch for custom UIs.
    """
    print(f"\n[Human approval required]")
    print(f"  Action : {action}")
    print(f"  Args   : {args}")
    answer = input("  Approve? [y/N] reason: ").strip()
    if answer.lower().startswith("y"):
        return Approved()
    reason = answer[1:].strip() if len(answer) > 1 else "rejected by human"
    return Rejected(reason)
