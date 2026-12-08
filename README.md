# Soteria

[![arXiv](https://img.shields.io/badge/arXiv-2611.17880-b31b1b.svg)](https://arxiv.org/abs/2611.17880)

Soteria keeps LLM agents within their policies. For each request the agent writes a
plan; Soteria proves with Dafny that the plan satisfies your policies before any tool
runs, then checks every actual tool call against the same policies.

[Release page](https://trustedagents.github.io/Soteria/) ·
[Paper (NeurIPS 2026)](https://arxiv.org/abs/2611.17880)

> A smoother integration API is in progress on the
> [`dev/soteria-refactor`](https://github.com/TrustedAgents/Soteria/tree/dev/soteria-refactor)
> branch.

## How it works

![Overview of Soteria (Figure 1 of the paper)](site/assets/overview.png)

*Figure 1 of the paper. Left, done once per domain: formal specifications and reusable
sub-plans derived from the policy document and the tool list. Right, for each task: the
planner proposes a plan, the verifier sends violations back with how to fix them, and
every tool call the executor proposes is checked before it runs.*

1. **Plan.** Soteria splits the conversation into sub-goals. For each one, an LLM
   planner writes a small plan in restricted Python: states, guarded branches, tool
   calls and calls to reusable sub-plans.
2. **Verify.** Soteria translates the plan, the tools' contracts and your policies
   into Dafny. It checks that every branch can be taken, every tool's precondition
   holds, and every policy holds on every path. Failed checks go back to the planner
   as diagnostics, and it tries again. A Z3 backend is also available.
3. **Enforce.** In PVSG mode (partially verified, spec-guarded) the plan guides the
   executor as a worklist, and the SpecGuard checks each tool call against the
   policies before it runs. A plan that still fails some proofs after the last retry
   can run, because the guard checks every call. PGAS mode instead enforces the plan
   as a strict state machine.

## Install

Needs Python 3.11+ (3.12 or 3.13 to run the τ² benchmark) and, for the default verifier,
[Dafny 4.10](https://github.com/dafny-lang/dafny/releases).

```bash
git clone https://github.com/TrustedAgents/Soteria.git
cd Soteria
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .            # pip install -e ".[dev]" adds pytest
```

## Configure

Start from the template and fill in your keys:

```bash
cp .soteria/settings.template.json .soteria/settings.json
```

Soteria reads `.soteria/settings.json`, searching upward from the current directory.
The file is ignored by Git. It looks like this:

```json
{
  "default": "openai",
  "providers": {
    "openai": { "model": "openai/gpt-4o", "api_key": "<your-openai-key>" },
    "anthropic": { "model": "anthropic/claude-sonnet-4-20250514", "api_key": "<your-anthropic-key>" }
  },
  "verifier_backend": "dafny",
  "dafny_config": { "dafny_path": "/path/to/dafny" }
}
```

- `default` picks the provider. `--model provider/name` on the command line, or
  `configure_lm("provider/name")`, picks another configured one.
- Soteria takes the key from `api_key` in this file, not from environment variables.
- Snowflake Cortex also needs `base_url`
  (`https://<account>.snowflakecomputing.com/api/v2/cortex/v1`). OpenRouter needs only
  `api_key`; pass the model as `--model openrouter/<vendor>/<model>`.
- `verifier_backend` is `dafny` (the default) or `z3`. Leave out `dafny_path` if
  `dafny` is on your `PATH`; `dafny_config.arguments` passes extra flags to Dafny.

## Use Soteria with your own tools

```python
from soteria.api import SoteriaAgent, configure_lm
from soteria.utils.compile import PlanRegistry, ToolRegistry, tool_def_from_callable
from soteria.verify import (And, Exists, ForAll, call, formula, happens_before,
                            input_of, output_of)
from soteria.verify.correctness import eq

# 1. Tools: your own functions, with contracts the verifier can use
def order_status(order_id: str) -> str:
    """Look up an order's status."""
    return shop.status(order_id)

def refund(order_id: str) -> str:
    """Refund an order."""
    return shop.refund(order_id)

tools = ToolRegistry()
tool_def_from_callable(order_status, tools, pre="order_id != ''")
tool_def_from_callable(refund, tools, pre="order_id != ''",
                       post="$__result__ == 'refunded'")

# 2. Policy over the call trace: refund only an order known to be delivered
r, s = call("r", "refund"), call("s", "order_status")
delivered = ForAll(r, desc="Refund only delivered orders",
    fix="Refund only if order_status returned 'delivered'.",
    body=Exists(s, fix="Call order_status before refund.", body=And(
        happens_before(s, r),
        eq(input_of(s, "order_id"), input_of(r, "order_id")),
        formula(lambda status: status == "delivered", output_of(s)))))

# 3. Agent: plans each request, proves the plan with Dafny, checks every call
configure_lm()  # model and API key from .soteria/settings.json
agent = SoteriaAgent(tool_registry=tools, plan_registry=PlanRegistry(), specs=[delivered],
                     domain_policy="Refund only delivered orders.", execution_mode="pvsg")
reply, state = agent.handle_user_message("Refund order A-17", agent.init_state())
print(reply.text)
```

- **Tools** are ordinary Python functions; `shop` stands for your own backend.
  Types come from the annotations, including Pydantic models and dataclasses. `pre`
  and `post` are the contracts the verifier relies on; `$__result__` is the return
  value.
- **Policies** are formulas over the calls in a trace. `desc` names the rule in
  reports, and `fix` tells the planner how to repair a plan that breaks it.
- **The agent** handles one user message at a time. `reply.kind` is `TEXT`,
  `TOOL_CALL` or `ESCALATE`.
- **Tools that run in your own environment** go in `external_tool_names`. Each call
  to one comes back as a `TOOL_CALL` reply with `tool_name` and `tool_args`; run it
  and continue with `agent.handle_tool_result(result, error, state)`.

Policy building blocks, all in `soteria.verify` except `eq`:

| Builder | Meaning |
|---|---|
| `call(name, tool)` | A call to `tool`, bound to `name` |
| `ForAll(q, body=…, fix=…, desc=…)`, `Exists(…)` | Every / some call `q` satisfies `body` |
| `And`, `Or`, `Not`, `Implies` | Combine conditions |
| `happens_before(a, b)` | Call `a` comes before call `b` |
| `input_of(c, "param")`, `output_of(c)` | A call's argument or result |
| `eq(x, y)` (`soteria.verify.correctness`), `formula(fn, *refs)` | Equality; any predicate over the referenced values |
| `value_flows(src, dst)` | `dst` is derived from `src` |

## Plans

The planner writes plans as restricted Python. You can also write reusable plans
yourself, verify them, and register them as sub-plans the planner may call:

```python
def refund_if_delivered(order_id: str) -> Outputs(result=str):
    requires(order_id != '')

    @state
    def lookup():
        status = call(order_status, order_id)
        goto(decide)

    @state
    def decide():
        if status == 'delivered':
            result = call(refund, order_id)
            goto(done)
        else:
            goto(not_delivered)

    accepting(done)
    halting(not_delivered)
```

```python
from soteria.plan import Plan
from soteria.verify import verify_plan

plans = PlanRegistry()  # pass this to SoteriaAgent as plan_registry
plan = Plan.parse_from(open("refund.plan").read(), tools, plans,
                       is_builtin=True)["refund_if_delivered"]
verify_plan(plan, specs=[delivered], tool_registry=tools)  # raises VerificationError
```

| Construct | Syntax |
|---|---|
| Plan | `def name(param: type) -> Outputs(out=type):`, or `def main():` |
| Contracts | `requires(expr)`, `ensures(expr)` |
| States | Nested `@state def name():`; the first one is the initial state |
| Tool call | `x = call(tool, args)` |
| Branches | `if` / `elif` / `else`, each ending in `goto(state)` |
| End states | `accepting(done)`, `halting(reason)` |
| Sub-plans | `match invoke(plan, args): case accepted(out): … case halted(): …` |
| Model judgment | `x: type = llm_eval(infer(args), hint='…', ensures='…')` |
| Loops | `x = for_each(elem, items, when=guard, do=tool(args))` |
| Expressions | Python style: `len(s)`, `e in s`, comprehensions, `all`, `any`, `a if c else b` |

The full reference, which the planner also reads, is
[`plan_syntax.md`](src/soteria/api/prompts/plan_syntax.md).

`AgentLoop` (in `soteria.api`) is the single-task alternative to `SoteriaAgent`: it
runs one task to completion under strict plan enforcement, with your plan or one the
planner writes, and `enable_time_travel=True` adds rewinding and replanning after
failed tool calls.

## Reproduce the paper (τ²-bench)

One-time setup, from the repository root. τ² needs Python 3.12 or 3.13:

```bash
git submodule update --init --recursive benchmarks/dependencies/tau2-bench
pip install -e benchmarks/dependencies/tau2-bench
export TAU2_DATA_DIR=$PWD/benchmarks/dependencies/tau2-bench/data
```

Then, from `benchmarks/tau2-bench/`, with `--domain airline` or `--domain retail`:

```bash
# Soteria (Table 1)
python run_conversational.py --domain airline --model <model> \
    --execution_mode pvsg --plan_retries 8 --temperature 0.0

# Baselines: no_guardrail, nemo_guardrail, agentspec or llm_judge
python run_conv_baselines.py --domain airline --model <model> \
    --baseline no_guardrail --temperature 0.0
```

- The simulated user runs on the same model unless you pass `--user_model`.
- `nemo_guardrail` needs `pip install nemoguardrails`. `agentspec` needs the
  `benchmarks/dependencies/AgentSpec` submodule.
- Runs save checkpoints; rerun the same command with `--resume` to continue.
  `--debug` saves a snapshot of every turn.
- The ablation adds these flags to the Soteria command:

  | Configuration | Extra flags |
  |---|---|
  | Plan-then-execute | `--disable_subplan --disable_verification --disable_spec_guard` |
  | + sub-plans | `--disable_verification --disable_spec_guard` |
  | + verification | `--disable_spec_guard` |
  | Full Soteria | none |

[`Evaluation.md`](benchmarks/tau2-bench/Evaluation.md) turns result files into the
paper's tables and figures. [`benchmarks/tau2-bench/README.md`](benchmarks/tau2-bench/README.md)
covers the remaining runners and options, and
[`benchmarks/toolathlon/README.md`](benchmarks/toolathlon/README.md) covers the
Toolathlon benchmark.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests                     # with τ² set up and Dafny on PATH
python -m pytest tests -m requires_dafny   # Dafny backend only
```

Tests marked `requires_tau2`, `requires_dafny` or `requires_api` skip when that
dependency is missing; API tests call a live model and run only with
`--run-api-tests`. The `unit` job in [`ci.yml`](.github/workflows/ci.yml) lists the
tests that need neither τ² nor Dafny.

## Repository layout

```
src/soteria/
  api/            SoteriaAgent, AgentLoop, planner, executor, PVSG loop, planner prompts
  plan/           plan data structures
  verify/         verify_plan, well-formedness checks, policy language, SpecGuard,
                  Dafny backend (dafny/)
  utils/          plan parser and compiler, tool and plan registries, Z3 encodings
  llm/            Snowflake Cortex adapter
  system.py       PGAS runtime (strict plan enforcement)
  settings.py     reads .soteria/settings.json
benchmarks/
  tau2-bench/     τ² airline and retail: tools, policies, plans, runners, plotting
  toolathlon/     Toolathlon tasks, with a mock MCP gateway
  dependencies/   submodules: tau2-bench, AgentSpec, Toolathlon
tests/            pytest suite
site/             release page, deployed to GitHub Pages
```
