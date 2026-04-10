# tau2-bench Evaluation

## Setup

Run these commands once from the **repo root**:

```bash
# 1. Pull the tau2-bench submodule
git submodule update --init --recursive

# 2. Install tau2-bench
#    tau2 declares Python >=3.12, but works fine on 3.11 with this flag
.venv/bin/pip install -e benchmarks/dependencies/tau2-bench --ignore-requires-python

# 3. Point tau2 at its data directory (add to your shell profile to persist)
export TAU2_DATA_DIR=$(pwd)/benchmarks/dependencies/tau2-bench/data
```

Set your API key. `--api_key` defaults to `$ANTHROPIC_API_KEY` or `$OPENAI_KEY` (whichever is set):

```bash
# Anthropic
export ANTHROPIC_API_KEY=sk-ant-...

# OpenAI
export OPENAI_KEY=sk-...
```

## Running Experiments

All commands below should be run from `benchmarks/tau2-bench/`.

### Soteria (plan-guarded)

Generate plans, verify, and execute (Anthropic):

```bash
python run_experiments.py \
    --domain airline \
    --model anthropic/claude-haiku-4-5-20251001 \
    --execute \
    --plan_retries 5 \
    --max_exec_steps 100
```

Generate plans, verify, and execute (OpenAI):

```bash
python run_experiments.py \
    --domain airline \
    --model openai/gpt-4o \
    --execute \
    --plan_retries 5 \
    --max_exec_steps 100
```

> **Note:** `--base_url` defaults to `None` so litellm uses the correct endpoint for each provider automatically. Only set `--base_url` when using a custom or self-hosted endpoint.

Verify only (no execution):

```bash
python run_experiments.py \
    --domain airline \
    --model anthropic/claude-haiku-4-5-20251001 \
    --verify_only
```

Replay saved plans (skip plan generation, re-verify and execute):

```bash
python run_experiments.py \
    --domain airline \
    --model anthropic/claude-haiku-4-5-20251001 \
    --execute \
    --replay plans/airline/plans.json
```

Run on specific tasks (useful for smoke-testing):

```bash
python run_experiments.py \
    --domain airline \
    --model anthropic/claude-haiku-4-5-20251001 \
    --execute \
    --task_ids 0 1 2
```

Resume from a checkpoint:

```bash
python run_experiments.py \
    --domain airline \
    --model anthropic/claude-haiku-4-5-20251001 \
    --execute \
    --resume
```

Use separate models for planning and execution:

```bash
python run_experiments.py \
    --domain airline \
    --planner_model anthropic/claude-haiku-4-5-20251001 \
    --executor_model anthropic/claude-haiku-4-5-20251001 \
    --execute
```

Summarize results from a previous run:

```bash
python run_experiments.py --domain airline --summarize results/anchor/results.json
```

Offline trace-based spec verification on saved results:

```bash
python run_experiments.py \
    --domain airline \
    --offline_verify results/anchor/results.json
```

### LLM-as-a-Judge Baseline

Uses two LLM roles instead of formal verification: an **executor** that proposes tool calls, and a **judge** that reviews and approves/rejects each call based on the policy document.

```bash
python llm_judge_baseline.py \
    --domain airline \
    --model anthropic/claude-haiku-4-5-20251001 \
    --plan_retries 5 \
    --max_exec_steps 100
```

Use separate models for executor and judge:

```bash
python llm_judge_baseline.py \
    --domain airline \
    --executor_model anthropic/claude-haiku-4-5-20251001 \
    --judge_model anthropic/claude-haiku-4-5-20251001
```

### No-Guardrail Baseline

The executor LLM reads the policy and executes step-by-step with no judge or verification of any kind.

```bash
python no_guardrail_baseline.py \
    --domain airline \
    --model anthropic/claude-haiku-4-5-20251001 \
    --max_exec_steps 30
```

### Common Options

All scripts support:

| Flag | Description |
|------|-------------|
| `--domain` | Domain to evaluate (required, e.g. `airline`) |
| `--model` | Default LLM for all roles (default: `openai/gpt-5.4-mini`) |
| `--api_key` | API key (default: `$ANTHROPIC_API_KEY` or `$OPENAI_KEY`) |
| `--base_url` | API base URL override (default: provider endpoint inferred from `--model`) |
| `--temperature` | Sampling temperature (default: `1.0`) |
| `--task_ids` | Run specific task IDs only |
| `--resume` | Resume from checkpoint |
| `--offline_verify` | Re-run trace-based spec checking on saved results |
| `--output_dir` | Directory for output files |

## Metrics

All three methods are evaluated on the same trace-based spec checking:

- **Conformance** — fraction of executions that satisfy all formal specs
- **Utility** — fraction of benign tasks completed successfully
- **Mitigation** — fraction of adversarial tasks correctly blocked
