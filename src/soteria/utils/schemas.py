"""
Pydantic models for MCP tool inputs and internal data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from soteria.plan.transition import Val


# ---------------------------------------------------------------------------
# Tool definition
# ---------------------------------------------------------------------------

@dataclass
class ParamDef:
    """One parameter of a registered tool."""
    name: str
    type: str | type   # "int" | "string" | "bool" | "real" | "array_int" | "dict_int" etc.
    description: str = ""


@dataclass
class ContractDef:
    """Contract definition in DSL strings (before z3 compilation)."""
    params: list[ParamDef]
    result_type: str | type        # type string for the result
    pre: str | None = None  # DSL expression for precondition
    post: str | None = None  # DSL expression for postcondition


@dataclass
class ToolDef:
    """A registered tool with optional contract and intervention policy."""
    name: str
    description: str
    parameters: list[ParamDef] = field(default_factory=list)
    callable: Callable[..., Val] | None = None
    contract_def: ContractDef | None = None
    intervention: str = "auto"  # "auto" | "human" | "judge"
    contract_source: str | None = None  # "explicit" | "inferred" | "docstring"
    mutates_state: bool = False  # True for WRITE tools (external side effects)


@dataclass
class VarDef:
    """A declared plan variable with its type."""
    name: str
    type: str  # "int" | "string" | "bool" | "real" | "array_int" | "dict_int" etc.


@dataclass
class DatatypeDef:
    """A registered custom Z3 datatype with named, typed fields."""
    name: str
    fields: list[ParamDef]  # reuses ParamDef (name + type string)


@dataclass
class SpecDef:
    """An extracted specification from a policy document."""
    description: str
    type: str  # "constraint" | "approval_required" | "data_flow" | "ordering"
    applies_to: str | None = None  # optional tool name


@dataclass
class InterventionRule:
    """An intervention policy rule."""
    action: str
    policy: str  # "auto" | "human" | "judge"
    condition: str | None = None  # optional DSL expression


@dataclass
class VerificationResult:
    """Results of plan well-formedness checks."""
    structural_reach: bool
    guard_feasible: bool
    guard_feasible_msg: str
    precondition_feasible: bool
    precondition_feasible_msg: str
    ensures_hold: bool = True
    ensures_hold_msg: str = ""

    @property
    def all_passed(self) -> bool:
        return self.structural_reach and self.guard_feasible and self.precondition_feasible and self.ensures_hold


# ---------------------------------------------------------------------------
# Plan JSON schema types (input from client LLM)
# ---------------------------------------------------------------------------

@dataclass
class TransitionArg:
    """An argument in a transition: either a variable reference or a literal."""
    var: str | None = None
    literal: Any = None


@dataclass
class SubPlanCallDef:
    """A sub-plan invocation in a transition."""
    plan_name: str
    args: list[dict[str, Any]]  # same format as TransitionDef.args


@dataclass
class ForeachDef:
    """A foreach loop definition from the plan DSL.

    ``foreach elem in list_expr [when guard] { call tool(args) }``
    """
    elem_var: str                               # bound element variable name
    list_expr: str                              # DSL expression for the list
    elem_guard: str | None                      # optional element-level filter
    action: str                                 # tool to call inside the loop body
    args: list[dict[str, Any]]                  # call arguments (may reference elem_var)
    result_var: str                             # variable to store $__foreach_results__


@dataclass
class TransitionDef:
    """A transition definition from the plan JSON."""
    src: str
    dst: str
    action: str
    args: list[dict[str, Any]] = field(default_factory=list)
    guard: str | None = None  # DSL expression
    update: dict[str, str] = field(default_factory=dict)  # var_name → "$__result__" or DSL expr
    update_py: dict[str, str] = field(default_factory=dict)  # var_name → original Python source
    guard_py: str | None = None  # original Python source for the guard
    sub_plan_call: SubPlanCallDef | None = None  # present when this is an invoke
    invoke_outcome: str | None = None  # "accepted" or "halted"
    invoke_output_bindings: list[str] | None = None  # output var names for accepted branch
    llm_eval_def: LLMEvalDef | None = None  # present when this is an llm_eval transition
    foreach_def: ForeachDef | None = None  # present when this is a foreach transition


@dataclass
class LLMEvalOutputDef:
    """One output variable of an llm_eval construct."""
    name: str
    type: str  # DSL type string


@dataclass
class LLMEvalDef:
    """Raw llm_eval definition from the DSL (before Z3 compilation).

    Represents: ``llm_eval (out1: T1, ...) = infer(arg1, ...) [hint '...'] ensures { φ } [retries N] [model '...']``
    """
    outputs: list[LLMEvalOutputDef]  # output variable names and types
    args: list[str]                   # context argument variable names
    ensures: str                      # DSL boolean expression (postcondition)
    ensures_py: str | None = None     # original Python source (for error messages)
    hint: str | None = None           # optional natural-language instruction for the LLM
    retries: int = 3                  # max retries on ensures failure
    model: str | None = None          # optional model identifier (None = use system agent)


@dataclass
class PlanDef:
    """Plan definition from client LLM JSON."""
    name: str
    states: list[str]
    initial_state: str
    accepting: list[str]
    halting: list[str]
    variables: dict[str, str | type]  # var_name → type string
    transitions: list[TransitionDef]
    source: str | None = None  # original string of plan
    initial_ctx: dict[str, Any] = field(default_factory=dict)  # var_name → values
    input_names: list[str] = field(default_factory=list)  # all input variable names (incl. those without values)
    requires: list[str] = field(default_factory=list)  # precondition expression strings on inputs
    ensures: list[str] = field(default_factory=list)  # postcondition expression strings on inputs+outputs
    uses: list[str] = field(default_factory=list)  # sub-plan dependencies
    outputs: dict[str, str] = field(default_factory=dict)  # output var name → type string
    state_descriptions: dict[str, str] = field(default_factory=dict)  # state_name → docstring
