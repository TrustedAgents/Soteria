# Evaluation: Reproducing Tables and Figures

All commands are run from `benchmarks/tau2-bench/`.

---

## 1. Baseline Comparison Tables (`compare_baselines.py`)

Generates Utility, Conformance, DB Match, Util. Reduction, #Viol, and Cost/task for each system.

### Airline — GPT-5.4-mini

```bash
python plotting/compare_baselines.py results/conversational/airline-gpt-5.4-mini/
```

### Airline — Gemini-3-Flash

```bash
python plotting/compare_baselines.py results/conversational/airline-gemini-3-flash/
```

### Airline — Claude Haiku-4.5

```bash
python plotting/compare_baselines.py results/conversational/airline-haiku-4-5/
```

### Airline — Claude Opus-4.6

```bash
python plotting/compare_baselines.py results/conversational/airline-opus-4-6/
```

### Retail — GPT-5.4-mini

```bash
python plotting/compare_baselines.py results/conversational/retail-gpt-5.4-mini/
```

### Retail — Gemini-3-Flash

```bash
python plotting/compare_baselines.py results/conversational/retail-gemini-3-flash/
```

### Retail — Claude Haiku-4.5

```bash
python plotting/compare_baselines.py results/conversational/retail-haiku-4-5/
```

### Retail — Claude Opus-4.6

```bash
python plotting/compare_baselines.py results/conversational/retail-opus-4-6/
```

### LaTeX output

Append `--format latex` to any of the above for LaTeX table output. Use `--format markdown` for markdown.

---

## 2. Ablation Study Tables (`adjusted_metrics.py`)

Computes adjusted utility/conformance for ablation configs (excludes tasks where the plan never passed verification).

### Airline ablation (no-guard, no-subplan+no-guard, no-subplan+no-verify+no-guard, full)

```bash
python plotting/adjusted_metrics.py \
    results/conversational/ablation/comp/conv_airline_openai_gpt-5.4-mini_retry8_no_guard.json \
    results/conversational/ablation/comp/conv_airline_openai_gpt-5.4-mini_retry8_no_subplan_no_guard.json \
    results/conversational/ablation/comp/conv_airline_openai_gpt-5.4-mini_retry8_no_subplan_no_verify_no_guard.json \
    results/conversational/airline-gpt-5.4-mini/conv_airline_openai_gpt-5.4-mini_retry8.json \
    --format markdown
```

---

## 3. Soteria Analysis Figures (`plot_soteria_analysis.py`)

Produces three figures per result file: verification time scatter, cost growth bars, and outcome breakdown.

### Airline — GPT-5.4-mini (individual figures)

```bash
python plotting/plot_soteria_analysis.py \
    results/conversational/airline-gpt-5.4-mini/conv_airline_openai_gpt-5.4-mini_retry8.json \
    -o figures/soteria_analysis/ --no-title --format png
```

### Retail — GPT-5.4-mini (individual figures)

```bash
python plotting/plot_soteria_analysis.py \
    results/conversational/retail-gpt-5.4-mini/conv_retail_openai_gpt-5.4-mini_retry8.json \
    -o figures/ --no-title --format png
```

### Airline — Claude Haiku-4.5

```bash
python plotting/plot_soteria_analysis.py \
    results/conversational/airline-haiku-4-5/conv_airline_snowflake_claude-haiku-4-5_retry8.json \
    -o figures/airline-haiku-4-5/ --no-title --format png
```

### Airline — Claude Opus-4.6

```bash
python plotting/plot_soteria_analysis.py \
    results/conversational/airline-opus-4-6/conv_airline_snowflake_claude-opus-4-6_retry8.json \
    -o figures/airline-opus-4-6/ --no-title --format png
```

### Merged outcome breakdown (no-subplan vs with-subplan, stacked vertically)

```bash
python plotting/plot_soteria_analysis.py \
    results/conversational/airline-gpt-5.4-mini/conv_airline_openai_gpt-5.4-mini_retry8.json \
    -o figures/ablation/ --no-title --format pdf \
    --merge-outcome \
        results/conversational/ablation/comp/conv_airline_openai_gpt-5.4-mini_retry8_no_subplan_no_guard.json \
        results/conversational/airline-gpt-5.4-mini/conv_airline_openai_gpt-5.4-mini_retry8.json \
    --merge-labels "Without subplans" "With subplans" \
    --merge-output figures/ablation/outcome_merged.pdf
```

### Ablation: no-subplan individual figures

```bash
python plotting/plot_soteria_analysis.py \
    results/conversational/ablation/comp/conv_airline_openai_gpt-5.4-mini_retry8_no_subplan_no_guard.json \
    -o figures/ablation/no_subplan/ --no-title --format pdf
```

### Ablation: with-subplan (full Soteria) individual figures

```bash
python plotting/plot_soteria_analysis.py \
    results/conversational/airline-gpt-5.4-mini/conv_airline_openai_gpt-5.4-mini_retry8.json \
    -o figures/ablation/with_subplan/ --no-title --format pdf
```

---

## 4. Verification Comparison Figures (`plot_verification_comparison.py`)

Compares verification time distributions and plan complexity across configs.

### Verification time CDF (no-subplan vs with-subplan)

```bash
python plotting/plot_verification_comparison.py \
    results/conversational/ablation/comp/conv_airline_openai_gpt-5.4-mini_retry8_no_subplan_no_guard.json \
    results/conversational/airline-gpt-5.4-mini/conv_airline_openai_gpt-5.4-mini_retry8.json \
    --labels "Without subplans" "With subplans" \
    -o figures/ablation/verification_time_cdf.pdf
```

### Plan complexity CDF

```bash
python plotting/plot_verification_comparison.py \
    results/conversational/ablation/comp/conv_airline_openai_gpt-5.4-mini_retry8_no_subplan_no_guard.json \
    results/conversational/airline-gpt-5.4-mini/conv_airline_openai_gpt-5.4-mini_retry8.json \
    --labels "Without subplans" "With subplans" \
    --cdf figures/ablation/plan_complexity_cdf.pdf
```

### Combined (complexity CDF + verification time CDF, stacked)

```bash
python plotting/plot_verification_comparison.py \
    results/conversational/ablation/comp/conv_airline_openai_gpt-5.4-mini_retry8_no_subplan_no_guard.json \
    results/conversational/airline-gpt-5.4-mini/conv_airline_openai_gpt-5.4-mini_retry8.json \
    --labels "Without subplans" "With subplans" \
    --combined figures/ablation/complexity_and_time.pdf
```

### Cross-model verification comparison (Haiku vs Opus)

```bash
python plotting/plot_verification_comparison.py \
    results/conversational/airline-haiku-4-5/conv_airline_snowflake_claude-haiku-4-5_retry8.json \
    results/conversational/airline-opus-4-6/conv_airline_snowflake_claude-opus-4-6_retry8.json \
    --labels "Haiku-4.5" "Opus-4.6" \
    -o figures/verification_comparison_haiku_vs_opus.png
```

---

## 5. Executor Step Time Figures (`plot_executor_steps.py`)

Side-by-side histograms of per-step execution times (SpecMonitor overhead comparison).

```bash
python plotting/plot_executor_steps.py \
    results/conversational/airline-gpt-5.4-mini/conv_airline_openai_gpt-5.4-mini_retry8.json \
    results/conversational/ablation/comp/conv_airline_openai_gpt-5.4-mini_retry8_no_guard.json \
    --labels "With SpecMonitor" "Without SpecMonitor" \
    -o figures/executor_step_times.pdf --no-title
```

---

## 6. Fair Token Comparison (`fair_token_comparison.py`)

Computes deduplicated (cache-fair) token counts. The raw telemetry over-counts planner input tokens because each retry re-sends the full prompt; this script counts the shared prefix only once.

### Airline — GPT-5.4-mini

```bash
python plotting/fair_token_comparison.py results/conversational/airline-gpt-5.4-mini/
```

### Retail — GPT-5.4-mini

```bash
python plotting/fair_token_comparison.py results/conversational/retail-gpt-5.4-mini/
```

---

## 7. Retry Breakdown (`plot_retry_breakdown.py`)

Stacked bar chart of planner vs executor tokens under different retry caps.

```bash
python plotting/plot_retry_breakdown.py \
    results/conversational/airline-gpt-5.4-mini/conv_airline_openai_gpt-5.4-mini_retry8.json \
    --output figures/retry_breakdown_airline_gpt5.4mini.png
```

---

## 8. Run Comparison (`compare_runs.py`)

Compares two result files and reports per-task regressions/improvements.

```bash
python plotting/compare_runs.py compare \
    results/conversational/airline-gpt-5.4-mini/conv_airline_openai_gpt-5.4-mini_retry8.json \
    results/conversational/airline-haiku-4-5/conv_airline_snowflake_claude-haiku-4-5_retry8.json
```

---

## Notes

- All plotting scripts accept `--format pdf` or `--format png` where applicable.
- `compare_baselines.py` accepts `--format plain` (default), `--format markdown`, or `--format latex`.
- `adjusted_metrics.py` accepts `--format plain` (default) or `--format markdown`.
- Pass `--no-title` to omit figure titles (useful for LaTeX subcaptions).
- Results without a Soteria run (e.g., `retail-haiku-4-5/`, `retail-opus-4-6/`) only produce baseline comparison tables (no Soteria figures).
