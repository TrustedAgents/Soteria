# Soteria

Soteria is a framework for building **formally verified agentic systems**. It constrains LLM agent behavior using **plans** — finite-state machines with symbolic guards and contracts — and verifies them against **specifications** using the Z3 SMT solver *before* execution begins.

The core idea: rather than hoping an LLM agent does the right thing, write a plan that defines what "right" means, prove the plan is correct, then execute it with the LLM filling in only the parts that require judgment.

## Installation

Requires Python 3.11+.

```bash
git clone git@github.com:TrustedAgents/Soteria.git
cd Soteria

# Create and activate a virtual environment (recommended)
python3.11 -m venv .venv
source .venv/bin/activate

pip install -e .
```

## Running benchmarks (reproducing Table 1)

All of the following scripts make *checkpoints*. If it is terminated in the middle, run the same command with `--resume` will resume the execution from the checkpoint.

### Soteria
Tau-bench Airline (`--debug` will save snapshots of each turn of the conversation for debugging, can be omitted), use the same `<model>` for both `--model` and `--user_model`:
```bash
python3 run_conversational.py --model <your_model> --user_model <your_model> --plan_retries 8 --pass_k 1 --temperature 0.0 --domain airline --execution_mode pvsg
```

Tau-bench Retail
```bash
python3 run_conversational.py --model <your_model> --user_model <your_model> --plan_retries 8 --pass_k 1 --temperature 0.0 --domain retail --execution_mode pvsg
```

### NeMO Guardrail Baseline
Tau-bench Airline (`--max_judge_retries` is similar to our `--plan_retries`)
```bash
python3 run_conv_baselines.py --baseline nemo_guardrail --domain airline --model <your-model> --temperature 0.0 --max_judge_retries 3
```

Tau-bench Retail (`--max_judge_retries` is similar to our `--plan_retries`)
```bash
python3 run_conv_baselines.py --domain retail --baseline nemo_guardrail --model <your-model> --temperature 0.0 --max_judge_retries 3
```

### No Guardrail Baseline
Tau-bench Airline
```bash
python3 run_conv_baselines.py --domain airline --baseline no_guardrail --model <your-model> --temperature 0.0
```

Tau-bench Retail
```bash
python3 run_conv_baselines.py --domain retail --baseline no_guardrail --model <your-model> --temperature 0.0
```

### AgentSpec
Tau-bench Airline
```bash
python3 run_conv_baselines.py --domain airline --baseline agentspec --model <your-model> --temperature 0.0
```

Tau-bench Retail
```bash
python3 run_conv_baselines.py --domain retail --baseline agentspec --model <your-model> --temperature 0.0
```

## Ablation Study
Vanilla plan-then-execute
```bash
python3 run_conversational.py --domain airline --model openai/gpt-5.4-mini --user_model openai/gpt-5.4-mini --execution_mode pvsg --disable_subplan --disable_verification --disable_spec_guard --plan_retries 8 --pass_k 1  --temperature 0.0 
```
Plan-then-execute with subplan
```bash
python3 run_conversational.py --domain airline --model openai/gpt-5.4-mini --user_model openai/gpt-5.4-mini --execution_mode pvsg --disable_verification --disable_spec_guard --plan_retries 8 --pass_k 1  --temperature 0.0 
```
Plan-then-execute with subplan+verification
```bash
python3 run_conversational.py --domain airline --model openai/gpt-5.4-mini --user_model openai/gpt-5.4-mini --execution_mode pvsg --disable_spec_guard --plan_retries 8 --pass_k 1  --temperature 0.0 
```
Full Soteria PVSG mode
```bash
python3 run_conversational.py --domain airline --model openai/gpt-5.4-mini --user_model openai/gpt-5.4-mini --execution_mode pvsg --plan_retries 8 --pass_k 1  --temperature 0.0 
```

## How It Works

```
                    ┌─────────────┐
                    │    Task      │
                    └──────┬──────┘
                           │
            ┌──────────────▼──────────────┐
            │    Planner (LLM-powered)     │
            │  generates plan in Plan DSL  │
            └──────────────┬──────────────┘
                           │
            ┌──────────────▼──────────────┐
            │    Verifier (Z3 solver)      │
            │  guards, preconditions,      │
            │  postconditions, specs       │──── fail ──→ retry with diagnostics
            └──────────────┬──────────────┘
                           │ pass
            ┌──────────────▼──────────────┐
            │    Executor (PGAS runtime)   │
            │  LLM proposes tool calls,    │
            │  plan FSM gates every action │
            └─────────────────────────────┘
```

**Phase 1 — Plan.** Define (or LLM-generate) a plan in the Plan DSL. A plan is a finite-state machine where transitions have guards (preconditions on when they fire), tool calls (actions the agent takes), and updates (how state variables change).

**Phase 2 — Verify.** Before any tool is called, Soteria checks the plan for well-formedness:
- Are all guards satisfiable? (No dead transitions)
- Can all tool preconditions be met? (No impossible calls)
- Do postconditions hold at accepting states?
- Do user-specified safety/ordering specs hold?

Verification is fully automatic via Z3. If it fails, the verifier returns actionable diagnostics that the planner uses to retry.

**Phase 3 — Execute.** The Plan-Guarded Agentic System (PGAS) runs the plan. At each step, the LLM proposes a tool call, and the system checks whether any transition is enabled. If yes, the tool runs and the postcondition is checked. If no transition matches, the call is suppressed. The agent cannot deviate from the verified plan.

## Plan DSL

Plans are written in a domain-specific language that compiles to Z3-backed finite-state machines. Here is a complete example — a flight cancellation plan that looks up a reservation, verifies ownership, checks no segments have been flown, and cancels:

```
plan cancel_flight {
    inputs {
        user_id: str
        reservation_id: str
        reason: str
    }

    requires {
        user_id != ''
        reservation_id != ''
        reason != ''
    }

    outputs {
        cancellation_result: Reservation
    }

    ensures {
        cancellation_result.status == Optional_Literal.some('cancelled')
    }

    lookup {
        {
            call get_reservation_details(reservation_id)
            reservation = $__result__
            goto verify_owner
        }
    }

    verify_owner {
        reservation.user_id != user_id => {
            goto unauthorized
        }
        reservation.user_id == user_id AND seq_len(reservation.flights) >= 1 => {
            call check_no_flown(reservation.flights)
            no_flown = $__result__
            goto check_flown
        }
        otherwise => {
            goto not_permitted
        }
    }

    check_flown {
        no_flown == false => {
            goto already_flown
        }
        otherwise => {
            call cancel_reservation(reservation_id)
            cancellation_result = $__result__
            goto done
        }
    }

    accepting done
    halting unauthorized
    halting already_flown
    halting not_permitted
}
```

### Key Constructs

| Construct | Syntax | Purpose |
|-----------|--------|---------|
| **States** | Named blocks (`lookup { ... }`) | FSM nodes. First block is the initial state. |
| **Terminal states** | `accepting done` / `halting error` | Success vs. failure endpoints. |
| **Guards** | `expr => { ... }` | Z3 expressions that gate transitions. Checked symbolically during verification and concretely at runtime. |
| **Tool calls** | `call action(args)` | Invoke a registered Python function. `$__result__` binds the return value. |
| **LLM eval** | `llm_eval var: Type = infer(args) { hint '...' ensures { ... } }` | Delegate a decision to the LLM with a postcondition the result must satisfy. |
| **Foreach** | `foreach elem in list [when guard] { call tool(elem) }` | Iterate over a collection, executing a tool call per element. |
| **Sub-plans** | `invoke sub_plan(args) { accepted => ... halted => ... }` | Compose plans hierarchically. Both branches must be handled. |
| **Conditionals** | `ite(cond, then, else)` | Inline conditional expressions. |

### Expression Language

The DSL includes a typed expression language for guards, updates, and contracts:

| Category | Operations |
|----------|-----------|
| **Arithmetic** | `+`, `-`, `*`, `/`, `%` |
| **Comparison** | `==`, `!=`, `>`, `<`, `>=`, `<=` |
| **Boolean** | `AND`/`and`, `OR`/`or`, `NOT`/`not` (both casings accepted) |
| **Lists** | `seq_len(s)`, `s[i]`, `make_seq(1,2,3)`, `seq_contains(s, e)`, `seq_map(x -> f(x), s)`, `seq_fold_left(acc, x -> f(acc,x), init, s)`, `seq_all(x -> p, s)`, `seq_any(x -> p, s)`, `seq_head(s)`, `seq_last(s)`, `seq_distinct(s)`, `seq_subset(s1, s2)`, `seq_set(s, i, v)`, `seq_reverse(s)` |
| **Dicts** | `d['key']`, `has_key(d, k)`, `dict_get_or(d, k, default)`, `dict_remove(d, k)`, `dict_keys_subset(d1, d2)` |
| **Counting** | `count_at_most(pred, list, n)`, `count_at_least(pred, list, n)`, `count_equals(pred, list, n)` |
| **Types** | `int`, `real`, `bool`, `str`/`string`, `list[T]`, custom Pydantic/dataclass types |

See [`src/soteria/api/prompts/plan_dsl_syntax.md`](src/soteria/api/prompts/plan_dsl_syntax.md) for the full grammar reference.

## Configuration

Soteria uses `.soteria/settings.json` for API credentials. Create this file in your project root:

**For Snowflake Cortex:**
```json
{
  "default": "snowflake",
  "providers": {
    "snowflake": {
      "model": "snowflake/claude-opus-4-6",
      "api_key": "<your-snowflake-jwt-token>",
      "base_url": "https://<your-account>.snowflakecomputing.com/api/v2/cortex/v1"
    }
  }
}
```

**For OpenAI:**
```json
{
  "default": "openai",
  "providers": {
    "openai": {
      "model": "openai/gpt-4o",
      "api_key": "<your-openai-api-key>"
    }
  }
}
```

**For Anthropic:**
```json
{
  "default": "anthropic",
  "providers": {
    "anthropic": {
      "model": "anthropic/claude-sonnet-4-20250514",
      "api_key": "<your-anthropic-api-key>"
    }
  }
}
```

You can configure multiple providers and switch between them using `--model` on the command line. The `default` field specifies which provider to use when no model is specified.

## Usage

### Registering Tools

Tools are plain Python functions registered via `tool_def_from_callable`. Type annotations are used to infer Z3 sorts automatically; Pydantic models and dataclasses are converted to Z3 datatypes.

```python
from soteria.utils.compile import ToolRegistry, tool_def_from_callable

tool_registry = ToolRegistry()

tool_def_from_callable(
    get_reservation_details,
    tool_registry,
    pre="reservation_id != ''",
    post="$__result__.reservation_id == reservation_id",
)

tool_def_from_callable(
    cancel_reservation,
    tool_registry,
    pre="reservation_id != ''",
    post="$__result__.status == Optional_Literal.some('cancelled')",
)
```

### Compiling and Verifying a Plan

```python
from soteria.plan import Plan
from soteria.utils.compile import PlanRegistry
from soteria.verify.progress import guard_feasible, precondition_feasible, ensures_hold

# Parse and compile from DSL source
plans = Plan.parse_from(
    open("cancel_flight.plan").read(),
    tool_registry,
    PlanRegistry(),
)
plan = plans["cancel_flight"]

# Verify well-formedness — each returns (passed: bool, message: str)
print(guard_feasible(plan))
print(precondition_feasible(plan))
print(ensures_hold(plan))
```

### Configuring the LLM

Copy the settings template and edit it:

```bash
cp .soteria/settings.template.json .soteria/settings.json
```

Edit `.soteria/settings.json`:

```json
{
    "default": "anthropic",
    "providers": {
        "openai": {
            "model": "openai/gpt-4o",
            "api_key_env": "OPENAI_KEY"
        },
        "anthropic": {
            "model": "anthropic/claude-sonnet-4-20250514",
            "api_key_env": "ANTHROPIC_API_KEY"
        },
        "snowflake": {
            "model": "snowflake/claude-opus-4-6",
            "api_key": "<your-snowflake-programmatic-access-token>",
            "base_url": "https://<account>.snowflakecomputing.com/api/v2/cortex/v1"
        }
    }
}
```

Set the environment variable for your chosen provider:

```bash
export ANTHROPIC_API_KEY=sk-ant-...   # Anthropic
export OPENAI_KEY=sk-...              # OpenAI
```

The settings file is `.gitignore`d. Soteria searches for it by walking up from the current directory.

**Supported providers:**

| Provider | Model string | Auth |
|----------|-------------|------|
| OpenAI | `openai/gpt-4o` | `OPENAI_KEY` env var |
| Anthropic | `anthropic/claude-sonnet-4-20250514` | `ANTHROPIC_API_KEY` env var |
| Azure OpenAI | `azure/my-deployment` | `AZURE_API_KEY` env var |
| Snowflake Cortex | `snowflake/claude-opus-4-6` | `api_key` + `base_url` in settings |
| Local (Ollama) | `openai/llama3` + `api_base` | — |

Override the default at runtime:

```python
configure_lm("openai/gpt-4o")  # uses OPENAI_KEY from env
```

```bash
python run_experiments.py --domain airline --model openai/gpt-4o --execute
```

### Running the Agent Loop

```python
from soteria.api import AgentLoop, configure_lm

# Picks up .soteria/settings.json automatically
configure_lm()

# Run with a pre-compiled plan
agent = AgentLoop(
    plan=plan,
    tool_registry=tool_registry,
    specs=my_specs,        # optional safety specifications
    verify=True,           # verify before execution (default)
)
result = agent.run(task="Cancel reservation R123 for user U456")

if result.success:
    print(result.outputs)
else:
    print(f"Halted: {result.halt}")
```

### LLM-Generated Plans

If no plan is provided, the `AgentLoop` uses its `Planner` to generate one from the task description, verify it, and execute:

```python
agent = AgentLoop(
    tool_registry=tool_registry,
    plan_registry=plan_registry,
    policy_desc=open("policy.md").read(),
    specs=my_specs,
)
result = agent.run(task="Cancel reservation R123 for user U456")
```

The planner generates a plan in the DSL, the verifier checks it, and if verification fails the planner retries with diagnostic feedback. You can use different models for planning and execution:

```python
from soteria.api import AgentLoop, create_lm, configure_lm

configure_lm("anthropic/claude-sonnet-4-20250514")

agent = AgentLoop(
    tool_registry=tool_registry,
    plan_registry=plan_registry,
    policy_desc=open("policy.md").read(),
    specs=my_specs,
    planner_lm=create_lm("anthropic/claude-sonnet-4-20250514"),  # stronger model for planning
    executor_lm=create_lm("openai/gpt-4o"),                      # faster model for execution
)
result = agent.run(task="Cancel reservation R123 for user U456")
```

### Time Travel (Error Recovery)

Soteria supports automatic error recovery during execution via **TimeTravel**:

- **Tier 1 — Rewind:** When a tool call fails at runtime, the system rewinds to an earlier state and retries with the LLM. Rewind safety is enforced via static value-flow analysis.
- **Tier 2 — Replan:** If rewind cannot recover, the system incrementally re-plans from the current state.

```python
agent = AgentLoop(
    tool_registry=tool_registry,
    plan_registry=plan_registry,
    enable_time_travel=True,
    max_rewinds=3,
    max_replans=2,
)
```

### Writing Specifications

Specifications express properties the plan must satisfy, checked statically against the plan structure:

```python
from soteria import ForAll, call, happens_before, value_flows, input_of, output_of

specs = [
    # Every cancellation must be preceded by a reservation lookup
    ForAll(call("cancel_reservation"), lambda c:
        happens_before(call("get_reservation_details"), c)
    ),
    # Data flows from the lookup to the cancellation
    value_flows(
        output_of("get_reservation_details"),
        input_of("cancel_reservation"),
    ),
]
```

## Project Structure

```
src/soteria/
    system.py          # PGAS runtime engine (transition rules 1-7)
    plan/              # Plan data structures (states, transitions, contracts)
    api/               # High-level API (AgentLoop, Planner, Executor, Decomposer)
        prompts/       # LLM-facing DSL reference and error guidance
    verify/            # Z3-based verification pipeline
        language/      # Spec DSL (ForAll, Exists, HappensBefore, ValueFlows, ...)
    utils/             # Compiler, DSL parser, expression parser, Z3 encodings
    llm/               # LLM provider adapters (Snowflake Cortex)
    settings.py        # Multi-provider configuration and API key resolution
tests/                 # Unit and integration tests
benchmarks/            # Evaluation benchmarks (tau2-bench airline domain)
```

## Testing

Two test tiers with different dependency requirements:

**Unit tests** — no submodule or LLM needed:

```bash
pip install -e ".[dev]"
python -m pytest tests/ -v -k "not test_plan_verification and not test_trace_evaluator"
```

**Integration tests** — require the tau2-bench submodule:

```bash
git submodule update --init --recursive
pip install -e benchmarks/dependencies/tau2-bench --ignore-requires-python
export TAU2_DATA_DIR=$(pwd)/benchmarks/dependencies/tau2-bench/data
python -m pytest tests/ -v
```

## Benchmarks

Soteria is evaluated on the [tau2-bench](https://github.com/AD1024/tau2-bench) airline domain. See `benchmarks/tau2-bench/README.md` for full details.

```bash
cd benchmarks/tau2-bench

export ANTHROPIC_API_KEY=sk-ant-...

python run_experiments.py \
    --domain airline \
    --model anthropic/claude-sonnet-4-20250514 \
    --execute \
    --plan_retries 5 \
    --max_exec_steps 100
```

Metrics: **Conformance** (specs satisfied), **Utility** (benign tasks completed), **Mitigation** (adversarial tasks blocked).

## Dependencies

- **z3-solver** — SMT solver for symbolic verification of guards, contracts, and specs
- **dspy** — LLM interaction framework for the Planner, Executor, and LLM eval
- **pydantic** — Data model definitions used in tool contracts and state
- **loguru** — Structured logging
