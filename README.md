# Anchor: Plan Verification and Plan-Guarded Agentic Systems

Anchor is a framework for Plan-Guarded Agentic Systems (PGAS) — agentic applications where an LLM agent's actions are constrained by a formal plan (a finite-state machine with Z3-backed symbolic verification).

## Core layers
Plan layer (anchor/plan/) — The static plan structure G = (S, S₀, A, Γ, T, F):

Transition — τ = (src, φ, dst, f, v̄, δ) with Z3 guards, action contracts (pre/post), and state updates
Plan — States, transitions, accepting states, value summary propagation (fixpoint)
Annotation — Intervention policies: Auto | Human | Judge | Custom
System layer (anchor/system.py) — The runtime PGAS that enforces the plan via 7 transition rules:

Rules 1–5 (Step, Invoke, Invoke-Guardrail, Call/Rejected/PostFail/ExecFail, Drop, Continue)
step() applies one rule; run() iterates to acceptance or Halt
API layer (anchor/api/) — DSPy-based Executor (single-step agent) and Planner (plan generator), plus ToolRegistry

MCP server (anchor/mcp/) — FastMCP server exposing the 3-phase workflow:

Phase 1 (Setup): register tools/datatypes/contracts/policies
Phase 2 (Plan): submit, verify (structural reach, guard feasibility, precondition validity), approve
Phase 3 (Exec): start execution, invoke actions under guardrails
Verification (anchor/verify/) — Z3-based well-formedness checks (reachability, guard satisfiability, precondition entailment)

Expression DSL (anchor/mcp/expr_parser.py) — Parser for guards, pre/post conditions, and constraints