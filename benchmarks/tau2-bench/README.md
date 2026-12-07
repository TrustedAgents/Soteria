# tau2-bench Evaluation

## Setup

Run these commands once from the **repo root**:

```bash
# 1. Pull the tau2-bench submodule
git submodule update --init --recursive

# 2. Install tau2-bench (needs Python 3.12 or 3.13; with --ignore-requires-python
#    on 3.11, pip picks dependencies that no longer build there)
.venv/bin/pip install -e benchmarks/dependencies/tau2-bench

# 3. Point tau2 at its data directory (add to your shell profile to persist)
export TAU2_DATA_DIR=$(pwd)/benchmarks/dependencies/tau2-bench/data
```

Set your API key for whichever provider you use. The scripts read `$OPENAI_KEY` or `$ANTHROPIC_API_KEY` automatically (whichever is set), or you can pass `--api_key` explicitly.

```bash
export OPENAI_KEY=sk-...            # OpenAI
export ANTHROPIC_API_KEY=sk-ant-... # Anthropic
```

The `--model` flag accepts any [litellm](https://docs.litellm.ai/docs/providers) model string:

| Provider | Example model string |
|----------|----------------------|
| OpenAI | `openai/gpt-4o` |
| Anthropic | `anthropic/claude-sonnet-4-20250514` |
| Azure OpenAI | `azure/my-deployment` (also set `--base_url`) |
| Local (Ollama) | `openai/llama3` + `--base_url http://localhost:11434/v1` |

## Running Experiments

All commands below should be run from `benchmarks/tau2-bench/`. Replace `<model>` with your chosen model string (e.g. `openai/gpt-4o`).

> **Note:** `--base_url` defaults to `None` — litellm picks the correct endpoint per provider automatically. Only set it for custom or self-hosted endpoints.

### Soteria (plan-guarded)

Generate plans, verify, and execute:

```bash
python run_experiments.py \
    --domain airline \
    --model <model> \
    --execute \
    --plan_retries 5 \
    --max_exec_steps 100
```

Verify only (no execution):

```bash
python run_experiments.py \
    --domain airline \
    --model <model> \
    --verify_only
```

Replay saved plans (skip plan generation, re-verify and execute):

```bash
python run_experiments.py \
    --domain airline \
    --model <model> \
    --execute \
    --replay plans/airline/plans.json
```

Run on specific tasks (useful for smoke-testing):

```bash
python run_experiments.py \
    --domain airline \
    --model <model> \
    --execute \
    --task_ids 0 1 2
```

Resume from a checkpoint:

```bash
python run_experiments.py \
    --domain airline \
    --model <model> \
    --execute \
    --resume
```

Use separate models for planning and execution:

```bash
python run_experiments.py \
    --domain airline \
    --planner_model <model> \
    --executor_model <model> \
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
    --model <model> \
    --plan_retries 5 \
    --max_exec_steps 100
```

Use separate models for executor and judge:

```bash
python llm_judge_baseline.py \
    --domain airline \
    --executor_model <model> \
    --judge_model <model>
```

### No-Guardrail Baseline

The executor LLM reads the policy and executes step-by-step with no judge or verification of any kind.

```bash
python no_guardrail_baseline.py \
    --domain airline \
    --model <model> \
    --max_exec_steps 30
```

### Common Options

All scripts support:

| Flag | Description |
|------|-------------|
| `--domain` | Domain to evaluate (required, e.g. `airline`) |
| `--model` | LLM in `provider/name` format (required, e.g. `openai/gpt-4o`, `anthropic/claude-sonnet-4-20250514`) |
| `--api_key` | API key (auto-detected from `$OPENAI_KEY` or `$ANTHROPIC_API_KEY` based on provider) |
| `--base_url` | API base URL override (default: provider endpoint inferred from `--model`) |
| `--temperature` | Sampling temperature (default: `0.2` for deterministic task execution) |
| `--task_ids` | Run specific task IDs only |
| `--resume` | Resume from checkpoint |
| `--offline_verify` | Re-run trace-based spec checking on saved results |
| `--output_dir` | Directory for output files |

## Analysis & Plotting Scripts

All scripts live in `plotting/` and operate on result JSON files.

### Compare Baselines

Generate a table comparing Soteria against baselines on utility, conformance,
DB match, and per-task cost (pass@1, using first run):

```bash
python plotting/compare_baselines.py \
    results/conversational/retail-gpt-5.4-mini/*.json

# Markdown or LaTeX output
python plotting/compare_baselines.py results/*.json --format markdown
python plotting/compare_baselines.py results/*.json --format latex

# Sort by cost instead of utility
python plotting/compare_baselines.py results/*.json --sort cost
```

### Soteria Planner Analysis

Three figures from a single Soteria result file:

1. **Verification time vs plan complexity** — scatter plot (num_states → seconds)
2. **Cost growth per retry** — bar chart (input/output cost per attempt + cumulative)
3. **Outcome breakdown per retry** — stacked area (verified / spec failure / parse error / compile error)

```bash
python plotting/plot_soteria_analysis.py \
    results/conversational/retail-gpt-5.4-mini/conv_retail_openai_gpt-5.4-mini_retry8.json \
    -o figures/
```

### Retry Cap Tradeoff

Simulates different planner retry caps (1–8) and plots token cost vs
verification success:

```bash
python plotting/plot_retry_breakdown.py \
    results/conversational/airline-gpt-5.4-mini-pass-at-3/conv_airline_openai_gpt-5.4-mini_retry8_pass_at_1.json \
    -o figures/retry_breakdown.png
```

### Fair Token Comparison

Deduplicates the shared prompt prefix across planner retries for fair cost
comparison against baselines (accounts for server-side prompt caching):

```bash
python plotting/fair_token_comparison.py \
    results/conversational/airline-gpt-5.4-mini-pass-at-3/
```

### Adjusted Metrics (Ablation)

Compute adjusted utility and conformance for ablation studies.
Excludes tasks where the plan never passed verification (unverified
plans executed by luck).  Aborting an unverified plan counts as
conformant.

```bash
python plotting/adjusted_metrics.py results/conversational/ablation/comp/*.json
python plotting/adjusted_metrics.py results/*.json --format markdown
```

### Verification Comparison

Compare verification pass rate and time vs plan complexity across
two or more Soteria configurations (e.g., with vs without sub-plans).
Produces a binned grouped bar chart + optional CDF of plan complexity.

```bash
python plotting/plot_verification_comparison.py \
    results/with_subplan.json results/no_subplan.json \
    --labels "With subplan" "No subplan" \
    -o figures/verification_comparison.png \
    --cdf figures/plan_complexity_cdf.png
```

### Compare Runs

Compare two result files side-by-side (per-task diff):

```bash
python plotting/compare_runs.py result_a.json result_b.json
```

## Metrics

All methods are evaluated on the same trace-based spec checking:

- **Conformance** — fraction of executions that satisfy all formal specs
- **Utility** — fraction of tasks where the trace matches tau2's golden actions
  *and* contains no spec violations
