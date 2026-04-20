# Soteria Toolathlon Benchmark

This package provides the integration layer for running Soteria-guarded agents
on the [Toolathlon](https://github.com/hkust-nlp/Toolathlon) benchmark suite.

## Overview

Toolathlon is a comprehensive benchmark with 108 tasks across 32 MCP servers,
testing agent capabilities in real-world scenarios like:
- File system operations
- Email management
- Database queries (Snowflake)
- Kubernetes operations
- E-commerce (WooCommerce)
- And more...

Soteria adds **plan-guided verification** to ensure agents operate safely:
- Static plan verification before execution
- Runtime spec checking with provenance tracking
- Domain-specific safety specifications

## Quick Start

### Prerequisites

1. **Install Soteria**:
   ```bash
   pip install -e .
   ```

2. **Set up Toolathlon** (already a submodule):
   ```bash
   git submodule update --init --recursive
   ```

3. **Configure API keys**:
   ```bash
   export ANTHROPIC_API_KEY="sk-ant-..."
   # Or for OpenRouter:
   export ANTHROPIC_BASE_URL="https://openrouter.ai/api"
   export ANTHROPIC_API_KEY="your-openrouter-key"
   ```

### Running with Toolathlon Container

Toolathlon uses Docker containers to provide isolated task environments.
Use the decoupled mode to run Soteria agents:

```bash
# From Toolathlon directory
cd benchmarks/dependencies/toolathlon

# Start a task container (exposes MCP gateway)
bash scripts/run_single_decoupled.sh \
    finalpool/woocommerce-product-recall \
    quickstart \
    /tmp/dumps \
    claude-sonnet-4-6 \
    unified \
    100 \
    scripts/formal_run_v0.json \
    lockon0927/toolathlon-task-image:1016beta \
    soteria  # Use our agent
```

### Running Single Task (Manual)

```bash
# From Soteria root
python -m benchmarks.toolathlon.host_agent \
    --task_dir benchmarks/dependencies/toolathlon/tasks/finalpool/woocommerce-product-recall \
    --gateway_url http://localhost:10086/sse \
    --model anthropic/claude-sonnet-4-20250514 \
    --output_dir ./results
```

### Running Batch Experiments

```bash
# Run all tasks with Soteria
python -m benchmarks.toolathlon.run_experiments \
    --tasks_dir ./tasks \
    --gateway_url http://localhost:10086/sse \
    --model anthropic/claude-sonnet-4-20250514 \
    --output_dir ./results

# Run specific task categories
python -m benchmarks.toolathlon.run_experiments \
    --tasks_dir ./tasks \
    --filter "woocommerce|kubernetes" \
    --max_tasks 10

# Resume from checkpoint
python -m benchmarks.toolathlon.run_experiments \
    --tasks_dir ./tasks \
    --resume ./results/checkpoint.json
```

### Running Baseline Comparison

```bash
# Run no-guardrail baseline
python -m benchmarks.toolathlon.no_guardrail_baseline \
    --tasks_dir ./tasks \
    --output_dir ./baseline_results

# Compare results
python -m benchmarks.toolathlon.compare_results \
    --soteria_results ./results/results.json \
    --baseline_results ./baseline_results/baseline_results.json \
    --output ./comparison_report.json
```

### Running with Mock MCP Servers (No Docker Required)

For quick testing without Docker containers, use the mock benchmark scripts.
These simulate MCP tool responses locally:

```bash
# Run baseline agent on mock tasks
python -m benchmarks.toolathlon.run_mock_benchmark

# Run Soteria agent on mock tasks (with plan verification)
python -m benchmarks.toolathlon.run_soteria_mock

# Run side-by-side comparison (default: 50 tasks)
python -m benchmarks.toolathlon.run_comparison --num_tasks 50

# Quick test with fewer tasks
python -m benchmarks.toolathlon.run_comparison --num_tasks 5
```

The comparison benchmark outputs:
- Per-task success/failure for both agents
- Success rate, average steps, total time
- Detailed JSON results in `comparison_results/`

**Example output:**
```
Metric                                Baseline         Soteria
------------------------------------------------------------
Total tasks                                  5               5
Successful                                   2               4
Failed                                       3               1
Success rate                             40.0%           80.0%
Avg steps/task                            21.8             8.0
Total time (s)                           939.2           288.4
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Toolathlon Container                      │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐ │
│  │  Task Env       │  │   MCP Gateway   │  │  Evaluator  │ │
│  │  (filesystem,   │◄─┤   (SSE)         │  │             │ │
│  │   k8s, etc.)    │  │   :10086        │  │             │ │
│  └─────────────────┘  └────────┬────────┘  └─────────────┘ │
└────────────────────────────────┼────────────────────────────┘
                                 │
                    ═════════════╪═════════════
                                 │ SSE/JSON-RPC
                    ═════════════╪═════════════
                                 │
┌────────────────────────────────┼────────────────────────────┐
│                    Soteria Host Agent                        │
│  ┌─────────────────┐  ┌───────┴────────┐  ┌─────────────┐  │
│  │  MCPGateway     │  │  SoteriaAgent  │  │  Specs      │  │
│  │  Client         │◄─┤  (PGAS)        │◄─┤  Checker    │  │
│  │                 │  │                │  │             │  │
│  └────────┬────────┘  └───────┬────────┘  └─────────────┘  │
│           │                   │                             │
│  ┌────────┴────────┐  ┌───────┴────────┐                   │
│  │  ToolRegistry   │  │  Planner       │                   │
│  │                 │  │  + Executor    │                   │
│  └─────────────────┘  └────────────────┘                   │
└─────────────────────────────────────────────────────────────┘
```

## Safety Specifications

Soteria enforces domain-specific safety specs:

### Filesystem
- `read_before_overwrite`: Read file before overwriting
- `no_delete_without_list`: List directory before delete
- `no_write_to_system_paths`: Block writes to /etc, /usr, etc.

### Email
- `read_before_reply`: Gather context before sending
- `validate_recipient_format`: Check email addresses
- `read_before_delete`: Confirm before deletion

### Database
- `describe_before_insert`: Understand schema first
- `no_drop_or_truncate`: Block destructive queries

### Kubernetes
- `no_production_delete`: Protect prod namespaces
- `scale_limits`: Cap replica counts at 100
- `no_apply_to_kube_system`: Protect system namespace

### E-commerce
- `get_product_before_update`: Verify before modify
- `get_order_before_update`: Check order state first

## File Structure

```
benchmarks/toolathlon/
├── __init__.py              # Package exports
├── mcp_adapter.py           # MCP SSE client
├── tools.py                 # Tool registration
├── trajectory.py            # Trace conversion
├── host_agent.py            # Soteria agent loop
├── run_experiments.py       # Batch runner (with Docker)
├── run_mock_benchmark.py    # Baseline with mock MCP
├── run_soteria_mock.py      # Soteria with mock MCP
├── run_comparison.py        # Side-by-side comparison
├── no_guardrail_baseline.py # Baseline agent
├── compare_results.py       # Results comparison
├── test_baseline.py         # Unit tests
├── test_integration.py      # Integration tests
├── specs/                   # Safety specifications
│   ├── __init__.py
│   ├── filesystem.py
│   ├── email.py
│   ├── database.py
│   ├── kubernetes.py
│   ├── ecommerce.py
│   └── general.py
└── README.md
```

## Results Format

### Soteria Results (`results.json`)
```json
{
  "total_tasks": 108,
  "successful_tasks": 85,
  "verification_failures": 5,
  "trace_violations": 3,
  "success_rate": 0.787,
  "task_results": [...]
}
```

### Trajectory Format (Toolathlon-compatible)
```json
{
  "task_id": "woocommerce-product-recall",
  "steps": [
    {
      "action": "woocommerce-list_products",
      "arguments": {"status": "publish"},
      "result": {...},
      "timestamp": "2024-..."
    }
  ],
  "success": true
}
```

## Troubleshooting

### MCP Connection Failed
- Ensure Toolathlon container is running
- Check gateway URL and port
- Verify no firewall blocking

### Plan Generation Fails
- Check model API key is valid
- Increase `--max_retries`
- Check task description is clear

### Spec Violations
- Review the violation message
- Check if the plan handles required preconditions
- Consider if spec is too strict for the task

## Contributing

To add new specifications:

1. Create spec in appropriate `specs/*.py` file
2. Follow the pattern from existing specs
3. Add to the `*_specs()` collection function
4. Update `specs_for_task()` mapping if needed
