# tau2-bench Evaluation

## Setup

1. Initialize the submodule:

```bash
git submodule update --init --recursive
```

2. Install tau2-bench:

```bash
pip install -e benchmarks/dependencies/tau2-bench
```

3. Set the data directory:

```bash
export TAU2_DATA_DIR=$(pwd)/benchmarks/dependencies/tau2-bench/data
```

## Running Experiments

All commands below should be run from `benchmarks/tau2-bench/`.

### Soteria (plan-guarded)

Generate plans, verify, and execute:

```bash
python run_experiments.py \
    --domain airline \
    --model openai/gpt-5.4-mini \
    --execute \
    --plan_retries 5 \
    --max_exec_steps 100
```

Verify only (no execution):

```bash
python run_experiments.py \
    --domain airline \
    --model openai/gpt-5.4-mini \
    --verify_only
```

Replay saved plans (skip plan generation, re-verify and execute):

```bash
python run_experiments.py \
    --domain airline \
    --model openai/gpt-5.4-mini \
    --execute \
    --replay plans/airline/plans.json
```

Run on specific tasks:

```bash
python run_experiments.py \
    --domain airline \
    --model openai/gpt-5.4-mini \
    --execute \
    --task_ids 0 1 2
```

Resume from a checkpoint:

```bash
python run_experiments.py \
    --domain airline \
    --model openai/gpt-5.4-mini \
    --execute \
    --resume
```

Use separate models for planning and execution:

```bash
python run_experiments.py \
    --domain airline \
    --planner_model openai/gpt-5.4-mini \
    --executor_model openai/gpt-5.4-mini \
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
    --model openai/gpt-5.4-mini \
    --plan_retries 5 \
    --max_exec_steps 100
```

Use separate models for executor and judge:

```bash
python llm_judge_baseline.py \
    --domain airline \
    --executor_model openai/gpt-5.4-mini \
    --judge_model openai/gpt-5.4-mini
```

### No-Guardrail Baseline

The executor LLM reads the policy and executes step-by-step with no judge or verification of any kind.

```bash
python no_guardrail_baseline.py \
    --domain airline \
    --model openai/gpt-5.4-mini \
    --max_exec_steps 30
```

### Common Options

All scripts support:

| Flag | Description |
|------|-------------|
| `--domain` | Domain to evaluate (required, e.g. `airline`) |
| `--model` | Default LLM for all roles (default: `openai/gpt-5.4-mini`) |
| `--api_key` | API key (default: `$OPENAI_KEY`) |
| `--base_url` | API base URL (default: OpenAI) |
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
