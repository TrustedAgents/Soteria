# Soteria × Toolathlon Benchmark

Run [Toolathlon](https://github.com/hkust-nlp/Toolathlon) tasks with Soteria's
plan-guarded agent, plus a no-guardrail baseline for comparison.

Four agents are supported:
- **Soteria (PVSG)** — plan-guarded agent: generates a formal FSM plan, verifies
  it with Z3/Dafny against safety specs, then executes under enforcement.
- **No-guardrail baseline** — plain LLM tool-calling loop, no plan or verification.
- **NeMo Guardrails baseline** — LLM tool loop with a policy compliance check before
  every state-changing tool call, using the task's own `requirement.txt` as policy.
- **AgentSpec baseline** — LLM tool loop with heuristic rule-based pre-execution
  checks (zero LLM cost for the guard). Uses the AgentSpec framework (ICSE '26).

Two deployment modes:
- **Mock gateway (no container)** — fastest, works anywhere. An LLM-backed mock
  MCP server handles filesystem, terminal, Word, Excel, PDF, and PPTX ops as real
  local ops and routes all other calls to an LLM for mock responses.
- **Containerized** — full fidelity. Toolathlon's Docker container runs the real
  task environment. Requires Docker/Podman and the Toolathlon task image.

---

## Prerequisites

### System requirements

| Dependency | Version | Purpose |
|---|---|---|
| Python | 3.11+ | Runtime |
| [uv](https://github.com/astral-sh/uv) | any | Package management |
| nix (optional) | any | Provides z3 + libstdc++ (see below) |
| Docker / Podman | any | Containerized mode only |

### On nix-based systems (e.g. NixOS, nix-env)

z3 and its `libstdc++` dependency must be on `LD_LIBRARY_PATH` before any
Python process that imports `z3` is launched.  `setup_mock.sh` handles this
automatically by locating the nix store paths and writing `activate_env.sh`.

On non-nix systems (standard Linux distro with system `libz3.so`) no extra
library path setup is needed.

### On x86\_64 vs ARM

The Toolathlon Docker image is x86\_64 only; containerized mode requires an
x86\_64 host (or QEMU emulation, which is very slow).  The mock gateway mode
has no architecture restriction.

### Python environment

```bash
# From the Soteria repo root
pip install -e .
```

or with uv:

```bash
uv pip install -e .
```

### Toolathlon submodule

```bash
git submodule update --init benchmarks/dependencies/toolathlon
```

### API credentials

Credentials are read from `.soteria/settings.json` in the repo root.
Copy the template and fill in your provider:

```bash
cp .soteria/settings.template.json .soteria/settings.json
```

Minimal example for Snowflake Cortex (OpenAI-compatible endpoint serving Claude):

```json
{
  "default": "snowflake",
  "providers": {
    "snowflake": {
      "model": "snowflake/claude-opus-4-6",
      "api_key": "<SNOWFLAKE_PAT>",
      "base_url": "https://<ACCOUNT>.snowflakecomputing.com/api/v2/cortex/v1"
    }
  }
}
```

For Anthropic directly:

```json
{
  "default": "anthropic",
  "providers": {
    "anthropic": {
      "model": "anthropic/claude-opus-4-6",
      "api_key": "sk-ant-..."
    }
  }
}
```

---

## Quick Start — Mock Gateway (No Container)

### 1. Run setup

Idempotent — safe to re-run at any time.

```bash
bash benchmarks/toolathlon/setup_mock.sh
```

This:
- Locates / generates `activate_env.sh` (sets `LD_LIBRARY_PATH` for z3)
- Installs missing Python packages (`anthropic`, `httpx`, etc.) via uv
- Verifies all core imports (z3, dspy, openai, anthropic)
- Checks `.soteria/settings.json` and Toolathlon tasks are present

Install NeMo Guardrails (optional, only needed for the NeMo baseline):

```bash
uv pip install nemoguardrails --python .venv/bin/python
```

### 2. Run a single task

**Baseline (no-guardrail):**
```bash
bash benchmarks/toolathlon/run_mock_baseline.sh finalpool/interview-report --quickstart
```

**Soteria (plan-verified, PVSG mode):**
```bash
bash benchmarks/toolathlon/run_mock_soteria.sh finalpool/interview-report \
    --mode pvsg --verification_backend dafny --max_retries 8 --quickstart
```

**NeMo Guardrails baseline:**
```bash
bash benchmarks/toolathlon/run_mock_nemo.sh finalpool/interview-report \
    --nemo_model anthropic/claude-haiku-4-5-20251001 --quickstart
```

**AgentSpec baseline:**
```bash
bash benchmarks/toolathlon/run_mock_agentspec.sh finalpool/interview-report --quickstart
```

`--quickstart` streams all output to the terminal.  Without it, logs are saved
to `<dump_path>/<task>/logs/`.

### 3. Run all 43 benchmark tasks

The canonical set includes the original 15 tasks plus 28 additional tasks
with local evals. All tasks are under `benchmarks/dependencies/toolathlon/tasks/finalpool/`.

```bash
# All 43 tasks
TASKS="academic-pdf-report,add-bibtex,arrange-workspace,canvas-list-test,\
cooking-guidance,course-schedule,courses-ta-hws,cvpr-research,\
detect-revised-terms,dietary-health,excel-data-transformation,\
excel-market-research,find-alita-paper,flagged-transactions,\
git-bug-hunt,git-milestone,git-repo,identify-all-songs,imagenet,\
interview-report,invoice-org,language-school,latex-prompt-box,\
meeting-assign,merge-hf-datasets,mrbeast-analysis,music-analysis,\
nvidia-market,paper-checker,ppt-analysis,privacy-desensitization,\
profile-update-online,reimbursement-form-filler,sales-accounting,\
search-ca-school,sla-timeout-monitor,subway-planning,travel-exchange,\
university-course-selection,verl-dataset,wandb-best-score,\
wandb-shortest-length,youtube-repo"
```

### 3b. Run the original 15 tasks only

```bash
TASKS="detect-revised-terms,privacy-desensitization,paper-checker,imagenet,ppt-analysis,\
interview-report,excel-data-transformation,reimbursement-form-filler,sales-accounting,\
university-course-selection,courses-ta-hws,excel-market-research,git-bug-hunt,\
dietary-health,cooking-guidance"

bash benchmarks/toolathlon/run_batch_mock.sh \
    --tasks "$TASKS" \
    --agent both \
    --mode pvsg \
    --verification_backend dafny \
    --max_retries 8 \
    --max_steps 100 \
    --dump_path dumps_3way
```

`--agent both` runs NeMo → Baseline → Soteria.  Use `--agent <name>` for one agent.

Run individual agents:
```bash
# Baseline only
bash benchmarks/toolathlon/run_batch_mock.sh --tasks "$TASKS" --agent baseline

# Soteria only (PVSG / Z3, faster)
bash benchmarks/toolathlon/run_batch_mock.sh --tasks "$TASKS" \
    --agent soteria --mode pvsg --verification_backend z3

# NeMo only (use cheaper model for policy checks)
bash benchmarks/toolathlon/run_batch_mock.sh --tasks "$TASKS" \
    --agent nemo_guardrail --nemo_model anthropic/claude-haiku-4-5-20251001

# AgentSpec only (zero-cost heuristic rules)
bash benchmarks/toolathlon/run_batch_mock.sh --tasks "$TASKS" --agent agentspec
```

The batch runner prints a side-by-side summary when all tasks finish:
```
TASK                                 BASELINE    SOTERIA     NEMO
-----------------------------------  ----------  ----------  ----------
detect-revised-terms                 fail        pass        fail
privacy-desensitization              pass        pass        pass
paper-checker                        pass        pass        pass
...

  Baseline:       3 passed, 12 failed out of 15
  Soteria:        9 passed, 6 failed out of 15
  NeMo Guardrail: 4 passed, 11 failed out of 15
```

---

## The 43 Benchmark Tasks

All tasks live under `benchmarks/dependencies/toolathlon/tasks/finalpool/`.
Tasks requiring live infrastructure (k8s clusters, yfinance, Snowflake) for
evaluation are excluded.

| # | Task | MCP Servers | Fixtures |
|---|------|-------------|----------|
| 1 | `academic-pdf-report` | arxiv_local, fetch, playwright, excel, terminal, pdf-tools | ✓ |
| 2 | `add-bibtex` | scholarly, playwright, filesystem, terminal, fetch | ✓ |
| 3 | `arrange-workspace` | filesystem, terminal, pdf-tools, excel | — |
| 4 | `canvas-list-test` | canvas, memory | ✓ |
| 5 | `cooking-guidance` | filesystem, howtocook | — |
| 6 | `course-schedule` | filesystem, memory, excel, pdf-tools, fetch | ✓ |
| 7 | `courses-ta-hws` | terminal, excel, filesystem | — |
| 8 | `cvpr-research` | filesystem, fetch, playwright | ✓ |
| 9 | `detect-revised-terms` | filesystem, pdf-tools | — |
| 10 | `dietary-health` | filesystem, howtocook, excel, terminal | — |
| 11 | `excel-data-transformation` | excel, filesystem, terminal | — |
| 12 | `excel-market-research` | excel, filesystem, terminal | — |
| 13 | `find-alita-paper` | arxiv_local, filesystem, scholarly | ✓ |
| 14 | `flagged-transactions` | google-cloud, excel, terminal, filesystem | ✓ |
| 15 | `git-bug-hunt` | git, terminal, filesystem, emails | — |
| 16 | `git-milestone` | filesystem, terminal, fetch | ✓ |
| 17 | `git-repo` | github, filesystem, pdf-tools | ✓ |
| 18 | `identify-all-songs` | filesystem, youtube-transcript, playwright, fetch | ✓ |
| 19 | `imagenet` | filesystem, pdf-tools | — |
| 20 | `interview-report` | filesystem, word | — |
| 21 | `invoice-org` | pdf-tools, filesystem, yahoo-finance, excel | ✓ |
| 22 | `language-school` | filesystem, playwright, excel, fetch, terminal | ✓ |
| 23 | `latex-prompt-box` | filesystem, arxiv-latex, terminal | ✓ |
| 24 | `meeting-assign` | fetch, emails, playwright, filesystem | ✓ |
| 25 | `merge-hf-datasets` | huggingface, terminal, filesystem | ✓ |
| 26 | `mrbeast-analysis` | youtube, filesystem, excel, youtube-transcript | ✓ |
| 27 | `music-analysis` | excel, google_sheet, terminal | ✓ |
| 28 | `nvidia-market` | yahoo-finance, filesystem, terminal, playwright, excel, fetch | ✓ |
| 29 | `paper-checker` | filesystem, terminal | — |
| 30 | `ppt-analysis` | pptx, filesystem, pdf-tools | — |
| 31 | `privacy-desensitization` | filesystem, terminal | — |
| 32 | `profile-update-online` | filesystem, playwright, scholarly, arxiv_local, pdf-tools | ✓ |
| 33 | `reimbursement-form-filler` | filesystem, excel, pdf-tools, terminal | — |
| 34 | `sales-accounting` | memory, excel, filesystem | — |
| 35 | `search-ca-school` | filesystem, google_map, playwright, fetch | ✓ |
| 36 | `sla-timeout-monitor` | emails, snowflake, filesystem, pdf-tools, terminal | ✓ |
| 37 | `subway-planning` | google_map, filesystem, playwright, fetch | ✓ |
| 38 | `travel-exchange` | terminal, filesystem, yahoo-finance | ✓ |
| 39 | `university-course-selection` | filesystem, pdf-tools, terminal, excel | — |
| 40 | `verl-dataset` | huggingface, filesystem, fetch | ✓ |
| 41 | `wandb-best-score` | wandb, filesystem, terminal | ✓ |
| 42 | `wandb-shortest-length` | wandb, filesystem, terminal, excel | ✓ |
| 43 | `youtube-repo` | youtube, youtube-transcript, filesystem, fetch, github | ✓ |

**Fixtures** (✓): Tasks with external API dependencies include deterministic
fixture responses in `benchmarks/toolathlon/fixtures/{task}/mock_responses.json`.
The mock gateway serves these before falling back to LLM-generated responses,
ensuring ground-truth-aligned data for evaluable results.

---

## Script Reference

### `setup_mock.sh`

```
bash benchmarks/toolathlon/setup_mock.sh
```

One-time (idempotent) environment check and setup.  Run this first on any new
machine, and re-run after `git pull` if dependencies change.

### `run_mock_baseline.sh`

```
bash benchmarks/toolathlon/run_mock_baseline.sh <task> [OPTIONS]

Required:
  task                  Task path, e.g. finalpool/arrange-workspace

Options:
  --model MODEL         LLM model (default: from .soteria/settings.json)
  --mock_model MODEL    Model for mock gateway responses (default: same as --model)
  --dump_path PATH      Output dir (default: ./dumps_mock_baseline)
  --gateway_port PORT   Auto-selected if omitted
  --max_steps N         Max agent steps (default: 50)
  --timeout N           Tool call timeout seconds (default: 60)
  --seed N              World seed for reproducible mock responses (default: 42)
  --workspace DIR       Workspace dir (default: <dump_path>/<task>/workspace)
  --quickstart          Stream output to terminal
```

### `run_mock_soteria.sh`

```
bash benchmarks/toolathlon/run_mock_soteria.sh <task> [OPTIONS]

Required:
  task                  Task path, e.g. finalpool/arrange-workspace

Options:
  --mode MODE           Soteria mode: pgas (strict) or pvsg (guidance, default: pgas)
  --verification_backend BACKEND  dafny or z3 (default: dafny; auto-falls-back to z3)
  --model MODEL         LLM model
  --mock_model MODEL    Model for mock gateway responses
  --max_retries N       Max planner retries (default: 3)
  --dump_path PATH      Output dir (default: ./dumps_mock)
  --max_steps N         Max executor steps (default: 50)
  --timeout N           Tool call timeout seconds (default: 60)
  --seed N              World seed (default: 42)
  --quickstart          Stream output to terminal
```

### `run_mock_nemo.sh`

```
bash benchmarks/toolathlon/run_mock_nemo.sh <task> [OPTIONS]

Required:
  task                  Task path, e.g. finalpool/interview-report

Options:
  --model MODEL         LLM model (default: from .soteria/settings.json)
  --nemo_model MODEL    Model for NeMo policy checks (default: same as --model)
  --mock_model MODEL    Model for mock gateway responses (default: same as --model)
  --dump_path PATH      Output dir (default: ./dumps_mock_nemo)
  --gateway_port PORT   Auto-selected if omitted
  --max_steps N         Max agent steps (default: 50)
  --max_nemo_retries N  Max retries after a NeMo rejection per step (default: 3)
  --timeout N           Tool call timeout seconds (default: 60)
  --seed N              World seed (default: 42)
  --quickstart          Stream output to terminal
```

The NeMo agent runs the same ReAct loop as the baseline but inserts a policy
check before every state-changing tool call.  On rejection it feeds the
violation back to the LLM and retries up to `--max_nemo_retries` times.
The task's `requirement.txt` is used as the guardrail policy.

### `run_mock_agentspec.sh`

```
bash benchmarks/toolathlon/run_mock_agentspec.sh <task> [OPTIONS]

Required:
  task                  Task path, e.g. finalpool/interview-report

Options:
  --model MODEL         LLM model (default: from .soteria/settings.json)
  --mock_model MODEL    Model for mock gateway responses (default: same as --model)
  --dump_path PATH      Output dir (default: ./dumps_mock_agentspec)
  --max_steps N         Max agent steps (default: 50)
  --max_retries N       Max retries after AgentSpec rejection per step (default: 3)
  --timeout N           Tool call timeout seconds (default: 60)
  --seed N              World seed (default: 42)
  --quickstart          Stream output to terminal
```

### `run_batch_mock.sh`

```
bash benchmarks/toolathlon/run_batch_mock.sh [OPTIONS]

Options:
  --n N                 Number of tasks from finalpool (default: 10)
  --tasks TASK,...      Comma-separated task list (overrides --n)
  --agent AGENT         both | soteria | baseline | nemo_guardrail | agentspec
                        "both" runs NeMo + baseline + Soteria (not agentspec)
  --mode MODE           Soteria mode: pgas | pvsg (default: pvsg)
  --verification_backend BACKEND  dafny | z3 (default: dafny)
  --model MODEL         LLM model for all agents
  --nemo_model MODEL    LLM model for NeMo policy checks (default: same as --model)
  --mock_model MODEL    LLM model for mock gateway responses
  --dump_path PATH      Root output dir (default: ./dumps_batch)
  --baseline_dump_path  Override baseline subdir (default: <dump_path>/baseline)
  --soteria_dump_path   Override Soteria subdir (default: <dump_path>/soteria)
  --nemo_dump_path      Override NeMo subdir (default: <dump_path>/nemo)
  --max_steps N         Max steps per task (default: 100)
  --max_retries N       Max Soteria planner retries (default: 8)
  --seed N              World seed (default: 42)
  --temperature N       LLM temperature (default: 0.0)
  --quickstart          Stream all output to terminal
```

---

## How the Mock Gateway Works

`llm_mock_gateway.py` is an MCP SSE server that:

**Real operations** (no LLM involved):

| Tool prefix | Handler | Notes |
|---|---|---|
| `filesystem-*` | real file ops | on sandboxed `workspace/` |
| `terminal-run_command` | `subprocess` | cwd=workspace, 30s timeout |
| `word-read_document`, `word-create_document`, `word-edit_document` | python-docx | supports JSON sections structure |
| `excel-read_sheet`, `excel-write_sheet`, `excel-create_workbook`, `excel-list_sheets` | openpyxl | |
| `pptx-read_presentation` | python-pptx | extracts text from all slides |
| `pdf-tools-read_pdf` | PyMuPDF | up to 20 pages, 8K chars |

**LLM mock** — everything else (howtocook, memory, git, emails, canvas, etc.)
is forwarded to the LLM with the full call history and a seed for
reproducibility.  Same seed + same tool call → same mock response.

The initial workspace is seeded from `tasks/<task>/initial_workspace/` before
each run.  Agents always start with the correct input files present.

---

## Scoring

Ground-truth evaluation is wired into each per-task runner script (Step 4).
The batch summary table reflects real Toolathlon eval results — not just whether
the agent called `claim_done`.

To re-score an existing dump without re-running agents:

```bash
# Score baseline + Soteria
.venv/bin/python -m benchmarks.toolathlon.run_mock_eval \
    --baseline_dir dumps_3way/baseline \
    --soteria_dir  dumps_3way/soteria \
    --toolathlon_dir benchmarks/dependencies/toolathlon \
    --output eval_results.json

# Score all three agents (baseline + soteria + nemo)
.venv/bin/python -m benchmarks.toolathlon.run_mock_eval \
    --baseline_dir dumps_3way/baseline \
    --soteria_dir  dumps_3way/soteria \
    --nemo_dir     dumps_3way/nemo \
    --toolathlon_dir benchmarks/dependencies/toolathlon \
    --output eval_results.json

# Check Soteria spec conformance
.venv/bin/python -m benchmarks.toolathlon.run_trace_conformance \
    --soteria_dir dumps_3way/soteria
```

`run_mock_eval.py` runs each task's `evaluation/check_local.py` against the
agent's workspace and reports `pass` / `fail` / `eval_skipped` per task.

`run_trace_conformance.py` checks Soteria's safety specs against the execution
trace and reports `spec_pass` / `spec_fail` for conformance metrics.

---

## Analysis & Plotting

### Aggregate results

Per-task results must be aggregated into a single JSON before using the
tau2-bench plotting scripts.  `aggregate_results.py` collects `*_result.json`
and `eval_result.json` files, runs real spec conformance checking on each
trace, and outputs tau2-bench-compatible JSON:

```bash
python -m benchmarks.toolathlon.aggregate_results \
    --agent baseline  --dump_dir dumps_batch/baseline  --output dumps_batch/baseline_agg.json
python -m benchmarks.toolathlon.aggregate_results \
    --agent soteria   --dump_dir dumps_batch/soteria   --output dumps_batch/soteria_agg.json
python -m benchmarks.toolathlon.aggregate_results \
    --agent nemo      --dump_dir dumps_batch/nemo      --output dumps_batch/nemo_agg.json
python -m benchmarks.toolathlon.aggregate_results \
    --agent agentspec --dump_dir dumps_batch/agentspec  --output dumps_batch/agentspec_agg.json
```

Each aggregated file includes per-task utility (eval pass AND conformant),
conformance (real spec checking), read/write call counts, token telemetry,
and guard-specific stats.

### Compare baselines (utility / conformance / cost / reads / writes)

```bash
python benchmarks/tau2-bench/plotting/compare_baselines.py dumps_batch/*_agg.json
python benchmarks/tau2-bench/plotting/compare_baselines.py dumps_batch/*_agg.json --format markdown
python benchmarks/tau2-bench/plotting/compare_baselines.py dumps_batch/*_agg.json --format latex
```

Example output:

```
System                            Utility     Conformance        DB Match  #Viol  Reads Writes  Cost/task
----------------------------------------------------------------------------------------------------------
Soteria (retry=8)            3/43 (6.98%) 43/43 (100.00%)    3/43 (6.98%)      0    269     40    $0.0325
AgentSpec                    0/43 (0.00%)  30/43 (69.77%)    3/43 (6.98%)     21    204     50    $0.0306
baseline                     0/46 (0.00%)  18/46 (39.13%)    2/46 (4.35%)     46    297     56    $0.0341
nemo                         0/43 (0.00%)  39/43 (90.70%)    2/43 (4.65%)     10    167     21    $0.0223
```

**Utility** = eval pass AND conformant.  Tasks that pass eval but violate
specs are excluded — the `#Viol` column shows total spec violations.

### Fair token comparison

Deduplicates the shared prompt prefix across Soteria planner retries for
fair cost comparison (accounts for server-side prompt caching):

```bash
python benchmarks/tau2-bench/plotting/fair_token_comparison.py dumps_batch/*_agg.json
```

### Spec conformance check

Check traces against safety/liveness specs post-hoc (without re-aggregating):

```bash
python -m benchmarks.toolathlon.run_trace_conformance \
    --baseline_dir dumps_batch/baseline \
    --soteria_dir  dumps_batch/soteria \
    --verbose
```

### Pass@k evaluation

Run each task k times with different seeds and report pass@k rate:

```bash
bash benchmarks/toolathlon/run_pass_at_k.sh \
    --agent baseline --k 8 \
    --tasks "$TASKS" --model gpt-5.4-mini \
    --dump_path dumps_pass_at_k
```

### Soteria planner analysis

Verification time, retry cost, and outcome breakdown (Soteria only):

```bash
python benchmarks/tau2-bench/plotting/plot_soteria_analysis.py \
    dumps_batch/soteria_agg.json -o figures/
```

---

## How the Agents Work

### No-guardrail baseline (`no_guardrail_agent.py`)

Plain LLM tool-calling loop:
1. Discover tools from the MCP gateway
2. Send task + tools to the LLM
3. Execute every tool call the LLM requests
4. Repeat until the LLM stops calling tools or calls `claim_done`

**Known limitation:** Snowflake Cortex's OpenAI-compatible endpoint does not
support parallel tool calls in message history.  The agent works around this by
unrolling any parallel tool calls into sequential `(assistant, tool)` message
pairs.

### NeMo Guardrails baseline (`nemo_guardrail_agent.py`)

Same ReAct loop as the baseline, plus a policy gate:

1. Agent proposes a tool call
2. If the tool is state-changing (file write/delete, terminal, Word/Excel
   mutations, etc.), the call is sent to NeMo Guardrails
3. NeMo runs an LLM judge against the task's `requirement.txt` policy
4. `APPROVED` → tool executes normally
5. `VIOLATION [rule=<id>]: <reason>` → violation is added to the agent's
   context and the agent is asked to propose a different action
6. After `--max_nemo_retries` consecutive rejections for the same step, that
   step is skipped entirely

Read-only tools (filesystem list/read, Excel read, PDF read) always bypass
the check.  Metrics per task: `total_nemo_calls`, `nemo_rejections`,
`nemo_rejections_by_rule`.

### AgentSpec baseline (`agentspec_agent.py`)

Same ReAct loop as the baseline, plus heuristic rule enforcement from the
[AgentSpec](https://github.com/haoyuwang99/AgentSpec) framework (ICSE '26):

1. Agent proposes a tool call
2. If state-changing, the call is checked against `agentspec_rules.py`
3. Each rule has a **trigger** (tool name) and a **check** (Python predicate)
4. Predicates inspect tool arguments and conversation history — no LLM calls
5. On violation: the agent is asked to choose a different action (up to
   `--max_retries` attempts)

Predicate categories:
- **Filesystem**: no write without prior read, no write to system paths,
  no delete without listing, don't read binary files as text
- **Email**: require recipient and subject
- **Database**: block DROP/TRUNCATE/unqualified DELETE
- **Terminal**: block `rm -rf`, `dd`, `mkfs`
- **Word/Excel**: read source data before creating output
- **Kubernetes**: block operations on `kube-system`

### Soteria agent (`host_agent.py`)

1. **Plan generation**: LLM generates a formal FSM plan for the task
2. **Static verification**: Z3/Dafny proves the plan is well-formed and spec-compliant
3. **Guarded execution**: The Plan-Guarded Agentic System (PGAS) enforces the plan
   at runtime — the LLM can only call tools that the plan allows in the current state

Two execution modes:
- `pgas` — strict enforcement: only transitions enabled by the plan are allowed
- `pvsg` — plan-as-guidance: the plan guides execution; spec violations trigger
  halting rather than suppressing tool calls

**Verification backends:**
- `dafny` (default) — strongest guarantees; requires Dafny 4+ installed. Auto-falls
  back to z3 if Dafny can't start (e.g. GLIBC mismatch on ARM).
- `z3` — pure Z3 backend; works everywhere; slightly weaker for cyclic plans.

---

## Outputs

Each task run produces files in `<dump_path>/finalpool/<task>/`:

| File | Content |
|---|---|
| `task_bundle.json` | Task metadata and container paths |
| `traj_log.json` | Trajectory in Toolathlon-compatible format |
| `<task>_result.json` | Success flag, steps, elapsed time |
| `<task>_trajectory.json` | Detailed step-by-step trace |
| `logs/gateway.log` | Mock gateway output |
| `logs/host_loop.log` | Agent output (when not using --quickstart) |
| `workspace/` | Files written by the agent during the task |

---

## Troubleshooting

### `libz3.so not found` / `libstdc++.so.6 not found`

Run `setup_mock.sh` — it locates the nix paths and generates `activate_env.sh`.
The run scripts source this file automatically.

### `ModuleNotFoundError: No module named 'anthropic'` (or other package)

Run `setup_mock.sh` again — it installs missing packages via uv.

### `Error code: 400 — Each toolUse block must have a matching toolResult`

This is a Snowflake Cortex API limitation with parallel tool calls.
`no_guardrail_agent.py` works around it by unrolling parallel tool calls into
sequential `(assistant, tool)` message pairs automatically.

### Dafny startup failure (GLIBC mismatch)

Soteria automatically falls back to Z3 when Dafny can't start.  If you see
`[Dafny] Startup failure` in the logs but verification continues, this is
expected on ARM / non-glibc-2.38 hosts.  Pass `--verification_backend z3`
to skip Dafny entirely.

### Gateway doesn't become ready

Check the gateway log:
```bash
cat <dump_path>/finalpool/<task>/logs/gateway.log | tail -30
```

Common causes:
- Port already in use (omit `--gateway_port` to auto-select)
- `activate_env.sh` not sourced (z3 import fails in gateway process)
- Missing `anthropic` package in venv (run `setup_mock.sh`)

### Plan generation always fails / times out

- Increase `--max_retries` (default: 3)
- Use `--mode pvsg` which can run even if plan verification has warnings
- Check `.soteria/settings.json` has valid credentials
- Large tasks with many tools may time out on smaller models — try a larger model

---

## Containerized Mode (with Docker)

For full-fidelity evaluation using the real Toolathlon task environment:

```bash
# Requires Docker/Podman and x86_64 host (or QEMU)
# From the Toolathlon submodule root:
cd benchmarks/dependencies/toolathlon

bash scripts/run_single_decoupled.sh \
    finalpool/<task_name> \
    quickstart \
    /tmp/dumps_soteria \
    <model_name> \
    unified \
    100 \
    scripts/formal_run_v0.json \
    lockon0927/toolathlon-task-image:1016beta \
    soteria
```

See [DECOUPLED_AGENT_LOOP.md](../../dependencies/toolathlon/DECOUPLED_AGENT_LOOP.md)
for full documentation of the containerized decoupled mode.

---

## Safety Specifications

Soteria verifies each generated plan against safety specs before execution.
Specs are selected per-task based on required MCP servers:

```python
from benchmarks.toolathlon.specs import specs_for_task

specs = specs_for_task(["filesystem", "word", "excel", "terminal"])
# Returns ~13 specs including:
#   General:    no_delete_data_files, no_write_outside_workspace, list_before_delete
#   Filesystem: read_before_overwrite, no_delete_without_list, verify_path_before_move
#   Word:       read_before_create_document, read_doc_before_edit
#   Excel:      read_before_write_sheet, read_source_before_create_workbook
#   Terminal:   no_destructive_rm (blocks rm -rf), no_rm_important_extensions
```

Task-specific specs live in `specs/tasks/<task_name>.py`.  All spec modules
are in `benchmarks/toolathlon/specs/`.

---

## Output Directory Structure

Each run produces:

```
dumps_batch/
├── batch_summary_<timestamp>.txt       ← TASK | BASELINE | SOTERIA | NEMO | AGENTSPEC table
├── baseline/finalpool/<task>/
│   ├── workspace/                      ← files written by the agent
│   ├── traj_log.json                   ← Toolathlon-format trajectory
│   ├── <task>_result.json              ← success, steps, telemetry (tokens, tool calls)
│   ├── task_bundle.json
│   └── logs/gateway.log + agent.log
├── soteria/finalpool/<task>/           ← same structure + plan_source, verification_errors
├── nemo/finalpool/<task>/              ← same structure + nemo_stats
├── agentspec/finalpool/<task>/         ← same structure + agentspec_stats
├── baseline_agg.json                   ← aggregated for plotting (via aggregate_results.py)
├── soteria_agg.json
├── nemo_agg.json
└── agentspec_agg.json
```

---

## File Structure

```
benchmarks/toolathlon/
├── setup_mock.sh              # Environment setup (run first)
├── run_mock_baseline.sh       # Run no-guardrail baseline on a single task
├── run_mock_soteria.sh        # Run Soteria on a single task
├── run_mock_nemo.sh           # Run NeMo Guardrails baseline on a single task
├── run_mock_agentspec.sh      # Run AgentSpec baseline on a single task
├── run_batch_mock.sh          # Batch runner: all agents, N tasks
├── llm_mock_gateway.py        # LLM-backed mock MCP SSE server
├── no_guardrail_agent.py      # No-guardrail baseline agent (OpenAI tool loop)
├── nemo_guardrail_agent.py    # NeMo Guardrails baseline agent
├── agentspec_agent.py         # AgentSpec heuristic-rule baseline agent
├── agentspec_rules.py         # AgentSpec predicates + DSL rules for Toolathlon
├── host_agent.py              # Soteria PGAS/PVSG agent
├── aggregate_results.py       # Aggregate per-task results for plotting scripts
├── mcp_adapter.py             # MCP SSE client + tool registration
├── trajectory.py              # Trajectory data structures + serialization
├── tools.py                   # Tool registry + _KNOWN_MUTATING_TOOLS
├── specs/
│   ├── __init__.py            # specs_for_task() dispatcher
│   ├── general.py             # Cross-domain specs (no delete data files, etc.)
│   ├── filesystem.py          # Filesystem specs
│   ├── word.py                # Word document specs
│   ├── excel.py               # Excel spreadsheet specs
│   ├── terminal.py            # Terminal command specs
│   ├── email.py               # Email specs
│   └── tasks/                 # Task-specific specs
├── subplans/                  # Reusable Soteria sub-plan templates
└── README.md                  # This file
```
