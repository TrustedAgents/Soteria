# Soteria

Soteria is a framework for building formally verified agentic systems. It constrains LLM agent behavior using **plans** — finite-state machines with symbolic guards and contracts — and verifies them against specifications using the Z3 SMT solver *before* execution begins.

The core idea: rather than hoping an LLM agent does the right thing, write a plan that defines what "right" means, prove the plan is correct, then execute it with the LLM filling in only the parts that require judgment.

## How It Works

A Soteria system has three phases:

1. **Plan** — Define (or LLM-generate) a plan in the Plan DSL. A plan is a finite-state machine where transitions have guards (preconditions on when they fire), tool calls (actions the agent takes), and updates (how state variables change).

2. **Verify** — Before any tool is called, Soteria checks the plan for well-formedness:
   - Are all guards satisfiable? (No dead transitions)
   - Can all tool preconditions be met? (No impossible calls)
   - Do postconditions hold at accepting states?
   - Do user-specified safety/ordering specs hold?

   Verification is fully automatic via Z3. If it fails, the verifier returns actionable diagnostics that the planner can use to retry.

3. **Execute** — The Plan-Guarded Agentic System (PGAS) runs the plan. At each step, the LLM proposes a tool call, and the system checks whether any transition is enabled for that call. If yes, the tool runs and the postcondition is checked. If no transition matches, the call is suppressed. The agent cannot deviate from the verified plan.

## Plan DSL

Plans are written in a domain-specific language. Here is a flight cancellation plan:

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

Key constructs:
- **States** are named blocks. `accepting` states mean success; `halting` states mean failure.
- **Guards** (`expr => { ... }`) control which transitions fire. Guards are Z3 expressions checked symbolically during verification and concretely at runtime.
- **Tool calls** (`call action(args)`) invoke registered Python functions. `$__result__` binds the return value.
- **LLM eval** (`llm_eval var: Type = infer(args) { hint '...' ensures { ... } }`) delegates a decision to the LLM with a postcondition the result must satisfy.
- **Foreach** (`foreach elem in list { call tool(elem) }`) iterates over collections.
- **Sub-plans** (`invoke sub_plan(args) { accepted => ... halted => ... }`) compose plans hierarchically.

The DSL supports lists (`seq_len`, `seq_map`, `seq_contains`, `seq_all`, `seq_any`, ...), dicts (`has_key`, `dict_get_or`, ...), conditionals (`ite`), and counting predicates (`count_at_most`, `count_at_least`). See `src/soteria/api/prompts/plan_dsl_syntax.md` for the full grammar reference.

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

## Usage

### Registering tools

Tools are plain Python functions registered via `tool_def_from_callable`. Type annotations are used to infer Z3 sorts automatically; Pydantic models and dataclasses are converted to Z3 datatypes.

```python
from soteria.utils.compile import ToolRegistry, tool_def_from_callable

tool_registry = ToolRegistry()

# Register a tool with pre/postconditions in the expression DSL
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

### Compiling and verifying a plan

```python
from soteria.plan import Plan
from soteria.utils.compile import PlanRegistry
from soteria.verify.progress import guard_feasible, precondition_feasible, ensures_hold

# Parse and compile from DSL source
# Returns dict[str, Plan] (a file can define multiple plans)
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

**Step 1.** Copy the settings template and edit it:

```bash
cp .soteria/settings.template.json .soteria/settings.json
```

**Step 2.** Edit `.soteria/settings.json` to configure your providers:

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
        }
    }
}
```

- `default` selects which provider to use. Change it to switch between models.
- `api_key_env` names an environment variable that holds the key — the actual secret is never in the file.
- Add as many providers as you like (Azure, local, etc.).

**Step 3.** Set the corresponding environment variable:

```bash
# For Anthropic (when default is "anthropic")
export ANTHROPIC_API_KEY=sk-ant-...

# For OpenAI (when default is "openai")
export OPENAI_KEY=sk-...
```

The settings file is `.gitignore`d so it won't be committed. Soteria searches for it by walking up from the current directory, so a single file at the repo root works for all subdirectories.

**Supported providers:**

| Provider | Model string | Environment variable |
|----------|-------------|----------------------|
| OpenAI | `openai/gpt-4o` | `OPENAI_KEY` |
| Anthropic | `anthropic/claude-sonnet-4-20250514` | `ANTHROPIC_API_KEY` |
| Azure OpenAI | `azure/my-deployment` | `AZURE_API_KEY` |
| Local (Ollama) | `openai/llama3` + `api_base="http://localhost:11434/v1"` | — |

You can override the default provider at runtime without editing the file:

```python
# Override via Python
configure_lm("openai/gpt-4o")  # uses OPENAI_KEY from env
```

```bash
# Override via CLI
python run_experiments.py --domain airline --model openai/gpt-4o --execute
```

### Running the agent loop

```python
from soteria.api import AgentLoop, configure_lm

# Picks up .soteria/settings.json automatically (uses the "default" provider)
configure_lm()

# Or override with a specific model
configure_lm("openai/gpt-4o", api_key="...")
configure_lm("anthropic/claude-sonnet-4-20250514", api_key="...")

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

### LLM-generated plans

If no plan is provided, the `AgentLoop` uses its `Planner` to generate one from the task description, verify it, and then execute:

```python
agent = AgentLoop(
    tool_registry=tool_registry,
    plan_registry=plan_registry,
    policy_desc=open("policy.md").read(),
    specs=my_specs,
)
result = agent.run(task="Cancel reservation R123 for user U456")
```

The planner generates a plan in the DSL, the verifier checks it, and if verification fails the planner retries with diagnostic feedback (up to a configurable number of retries).

You can use different models for planning and execution:

```python
from soteria.api import AgentLoop, create_lm, configure_lm

configure_lm("anthropic/claude-sonnet-4-20250514")  # global default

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

### Writing specifications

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
    system.py          # PGAS runtime engine (transition rules)
    plan/              # Plan data structures (states, transitions, contracts)
    api/               # High-level API (AgentLoop, Planner, Executor, Decomposer)
    verify/            # Z3-based verification pipeline
        language/      # Spec DSL (ForAll, Exists, HappensBefore, ValueFlows, ...)
    utils/             # Compiler, DSL parser, expression parser, Z3 encodings
tests/                 # Unit and integration tests
benchmarks/            # Evaluation benchmarks (tau2-bench airline domain)
```

## Testing

The test suite requires the tau2-bench submodule (airline domain tools). Set it up once:

```bash
git submodule update --init --recursive
# tau2 requires Python >=3.12, but works fine on 3.11 with --ignore-requires-python
.venv/bin/pip install -e benchmarks/dependencies/tau2-bench --ignore-requires-python
export TAU2_DATA_DIR=$(pwd)/benchmarks/dependencies/tau2-bench/data
```

Then run the tests:

```bash
# All tests (75 tests, ~2s)
python -m pytest tests/ -v

# Z3 encoding tests only
python -m pytest tests/test_list_dict_encoding.py -v

# Plan verification tests only (requires tau2-bench setup above)
python -m pytest tests/test_plan_verification.py -v
```

## Benchmarks

Soteria is evaluated on the [tau2-bench](https://github.com/AD1024/tau2-bench) airline domain. See `benchmarks/tau2-bench/README.md` for full details.

Quick start (after the tau2-bench setup above):

```bash
cd benchmarks/tau2-bench

# Set your API key for whichever provider you use
export OPENAI_KEY=sk-...            # OpenAI
export ANTHROPIC_API_KEY=sk-ant-... # Anthropic

# Run — substitute any litellm-supported model string
python run_experiments.py \
    --domain airline \
    --model openai/gpt-4o \
    --execute \
    --plan_retries 5 \
    --max_exec_steps 100
```

Metrics reported: **Conformance** (specs satisfied), **Utility** (benign tasks completed), **Mitigation** (adversarial tasks blocked).

## Dependencies

- **z3-solver** — SMT solver for symbolic verification of guards, contracts, and specs
- **dspy** — LLM interaction framework for the Planner, Executor, and LLM eval
- **pydantic** — Data model definitions used in tool contracts and state
- **loguru** — Structured logging
