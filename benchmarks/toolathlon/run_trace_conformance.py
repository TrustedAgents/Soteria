"""Check spec conformance for Toolathlon agent traces.

Reads traj_log.json from completed runs (baseline or Soteria), extracts the
tool-call sequence as TraceStep objects, then evaluates the domain safety specs
against the trace — exactly as tau2-bench does for airline/retail.

Usage:
    python -m benchmarks.toolathlon.run_trace_conformance [OPTIONS]

Options:
    --baseline_dir PATH    Baseline runs dir (default: ./dumps_mock_baseline)
    --soteria_dir PATH     Soteria runs dir (default: ./dumps_mock)
    --tasks_prefix PATH    Task prefix inside dump dir (default: finalpool)
    --output PATH          Output JSON file (default: ./conformance_results.json)
    --task TASK            Evaluate only this task name
    --verbose              Print per-spec pass/fail details

The script is intentionally independent of how the agent was run — it only
reads the serialised traj_log.json, so it works for both baseline and Soteria.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from loguru import logger

# ---------------------------------------------------------------------------
# MCP tool parameter schemas (needed to reconstruct named (param, value) pairs)
# These match the tool definitions in llm_mock_gateway.py.
# ---------------------------------------------------------------------------

# Map normalized tool name → ordered list of parameter names
# Normalized = MCP name with "-" replaced by "_", and server prefix kept.
_TOOL_PARAMS: dict[str, list[str]] = {
    # Filesystem
    "filesystem_read_file":         ["path"],
    "filesystem_write_file":        ["path", "content"],
    "filesystem_list_directory":    ["path"],
    "filesystem_create_directory":  ["path"],
    "filesystem_delete_file":       ["path"],
    "filesystem_move_file":         ["source", "destination"],
    "filesystem_get_file_info":     ["path"],
    "filesystem_search_files":      ["path", "pattern"],
    # Git
    "git_init":                     ["path"],
    "git_clone":                    ["url", "path"],
    "git_status":                   ["repo_path"],
    "git_add":                      ["repo_path", "files"],
    "git_commit":                   ["repo_path", "message"],
    "git_push":                     ["repo_path", "remote", "branch"],
    "git_pull":                     ["repo_path"],
    "git_log":                      ["repo_path", "max_count"],
    "git_diff":                     ["repo_path"],
    "git_branch":                   ["repo_path"],
    "git_checkout":                 ["repo_path", "branch_name", "create"],
    # Email
    "email_send":                   ["to", "subject", "body", "cc", "bcc"],
    "email_read":                   ["folder", "limit"],
    "email_search":                 ["query", "folder"],
    # Database / Snowflake
    "snowflake_query":              ["sql"],
    "snowflake_execute":            ["sql"],
    "database_query":               ["sql"],
    "database_execute":             ["sql"],
    # Kubernetes
    "kubernetes_get_pods":          ["namespace"],
    "kubernetes_delete_pod":        ["name", "namespace"],
    "kubernetes_get_deployments":   ["namespace"],
    "kubernetes_scale_deployment":  ["name", "replicas", "namespace"],
    "kubernetes_apply":             ["manifest"],
    "kubernetes_delete_deployment": ["name", "namespace"],
    # WooCommerce / eCommerce
    "woocommerce_get_products":     ["per_page", "page"],
    "woocommerce_update_product":   ["product_id", "data"],
    "woocommerce_get_orders":       ["per_page", "page", "status"],
    "woocommerce_update_order":     ["order_id", "data"],
}


def _normalize_name(mcp_name: str) -> str:
    """Normalize MCP tool name for spec matching: replace '-' with '_'."""
    return mcp_name.replace("-", "_")


def _build_inputs(tool_name: str, args: dict[str, Any]) -> list[tuple[str, Any]]:
    """Build (param_name, value) pairs for a tool call.

    Falls back to positional naming (arg0, arg1...) if the tool is unknown.
    """
    known_params = _TOOL_PARAMS.get(tool_name, [])
    if known_params:
        # Prefer named args dict; fall back to positional order
        result = []
        for p in known_params:
            if p in args:
                result.append((p, args[p]))
        # Also include any extra keys not in the schema
        for k, v in args.items():
            if k not in known_params:
                result.append((k, v))
        return result
    # Unknown tool — use dict items as-is
    return list(args.items())


# ---------------------------------------------------------------------------
# Trace extraction from traj_log.json
# ---------------------------------------------------------------------------

def extract_trace_from_traj_log(traj_log: dict) -> list:
    """Extract TraceStep-like dicts from a Toolathlon traj_log.json.

    The traj_log messages list contains entries like:
        {"role": "assistant", "tool_calls": [...], "tool_results": [...]}
    or (Soteria host agent format):
        {"role": "tool", "tool_call_id": ..., "content": ...}

    Returns a list of dicts with keys: action, inputs, output, state.
    These are converted to real TraceStep objects by the caller.
    """
    steps = []
    messages = traj_log.get("messages", [])

    # Build a lookup: tool_call_id → result content
    result_map: dict[str, Any] = {}
    for msg in messages:
        # no_guardrail format: tool_results in same entry
        if isinstance(msg.get("tool_results"), list):
            for tr in msg["tool_results"]:
                tc_id = tr.get("tool_call_id") or tr.get("id")
                if tc_id:
                    try:
                        result_map[tc_id] = json.loads(tr["result"]) if isinstance(tr.get("result"), str) else tr.get("result")
                    except (json.JSONDecodeError, TypeError):
                        result_map[tc_id] = tr.get("result")
        # host_agent / openai-sdk format: separate tool role messages
        if msg.get("role") == "tool":
            tc_id = msg.get("tool_call_id")
            if tc_id:
                try:
                    result_map[tc_id] = json.loads(msg["content"]) if isinstance(msg.get("content"), str) else msg.get("content")
                except (json.JSONDecodeError, TypeError):
                    result_map[tc_id] = msg.get("content")

    # Now extract tool calls in order
    step_idx = 0
    for msg in messages:
        tool_calls = msg.get("tool_calls", [])
        for tc in tool_calls:
            name = tc.get("name") or tc.get("function", {}).get("name", "")
            tc_id = tc.get("id")
            raw_args = tc.get("arguments") or tc.get("function", {}).get("arguments", {})

            if not name:
                continue

            # Parse arguments
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}

            normalized = _normalize_name(name)
            inputs = _build_inputs(normalized, args)
            output = result_map.get(tc_id) if tc_id else None

            steps.append({
                "action": normalized,
                "inputs": inputs,
                "output": output,
                "state": f"step_{step_idx}",
            })
            step_idx += 1

    return steps


# ---------------------------------------------------------------------------
# Conformance check
# ---------------------------------------------------------------------------

def check_conformance(
    trace_dicts: list[dict],
    mcp_servers: list[str],
    verbose: bool = False,
) -> dict[str, Any]:
    """Check spec conformance for a list of trace step dicts.

    Returns a dict with:
        conformant: bool
        violations: list of violation strings
        spec_results: {spec_description: None (pass) or error_string}
        total_steps: int
    """
    from soteria.verify.trace import TraceStep, check_all_specs
    from soteria.utils.registry import ToolRegistry
    from benchmarks.toolathlon.specs import specs_for_task

    # Convert dicts to TraceStep objects
    trace = [
        TraceStep(
            state=d["state"],
            inputs=d["inputs"],
            action=d["action"],
            output=d["output"],
            provenance=None,
            input_vars=None,
        )
        for d in trace_dicts
    ]

    # Get relevant specs
    specs = [s for s in specs_for_task(mcp_servers) if s is not None]
    if not specs:
        return {
            "conformant": True,
            "violations": [],
            "spec_results": {},
            "total_steps": len(trace),
            "note": "No specs applicable for this task's MCP servers",
        }

    # Build a minimal ToolRegistry (only needed for ValueFlows specs which
    # we don't use; passing empty registry is safe for ForAll/HappensBefore/
    # formula specs).
    registry = ToolRegistry()

    spec_results = check_all_specs(specs, trace, registry)

    violations = [
        f"{desc}: {err}"
        for desc, err in spec_results.items()
        if err is not None
    ]

    if verbose:
        for desc, err in spec_results.items():
            status = "PASS" if err is None else f"FAIL: {err}"
            logger.info(f"  [{status}] {desc}")

    return {
        "conformant": len(violations) == 0,
        "violations": violations,
        "spec_results": {k: v for k, v in spec_results.items()},
        "total_steps": len(trace),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_traj_log(task_dir: Path) -> Path | None:
    for c in [task_dir / "traj_log.json", task_dir / "logs" / "traj_log.json"]:
        if c.exists():
            return c
    return None


def _collect_tasks(dump_dir: Path, tasks_prefix: str) -> list[tuple[str, Path]]:
    base = dump_dir / tasks_prefix
    if not base.exists():
        return []
    return [
        (f"{tasks_prefix}/{task_name}", base / task_name)
        for task_name in sorted(os.listdir(base))
        if (base / task_name).is_dir() and _find_traj_log(base / task_name) is not None
    ]


def _get_mcp_servers(output_dir: Path) -> list[str]:
    """Read needed_mcp_servers from task_bundle.json if present."""
    bundle_file = output_dir / "task_bundle.json"
    if bundle_file.exists():
        try:
            bundle = json.loads(bundle_file.read_text())
            servers = bundle.get("needed_mcp_servers", [])
            if servers:
                return servers
        except Exception:
            pass
    # Infer from directory name as fallback
    name = output_dir.name.lower()
    servers = []
    if any(k in name for k in ("file", "arrange", "workspace", "doc", "pdf", "bibtex")):
        servers.append("filesystem")
    if any(k in name for k in ("git",)):
        servers.append("git")
    if any(k in name for k in ("email", "mail", "apply", "phd")):
        servers.append("emails")
    if any(k in name for k in ("k8s", "kube", "deploy")):
        servers.append("kubernetes")
    if any(k in name for k in ("shop", "woo", "product", "order", "sell")):
        servers.append("woocommerce")
    if any(k in name for k in ("snow", "database", "sql", "data")):
        servers.append("snowflake")
    return servers or ["filesystem"]  # default


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Check spec conformance for Toolathlon traces")
    parser.add_argument("--baseline_dir", default="dumps_batch/baseline")
    parser.add_argument("--soteria_dir", default="dumps_batch/soteria")
    parser.add_argument("--tasks_prefix", default="finalpool")
    parser.add_argument("--output", default="conformance_results.json")
    parser.add_argument("--task", default=None, help="Evaluate only this task name")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    baseline_dir = Path(args.baseline_dir)
    soteria_dir = Path(args.soteria_dir)
    output_path = Path(args.output)

    def _filter(pairs):
        if args.task:
            return [(tp, od) for tp, od in pairs if od.name == args.task]
        return pairs

    baseline_tasks = _filter(_collect_tasks(baseline_dir, args.tasks_prefix))
    soteria_tasks = _filter(_collect_tasks(soteria_dir, args.tasks_prefix))

    all_task_names = sorted(set(
        [od.name for _, od in baseline_tasks] +
        [od.name for _, od in soteria_tasks]
    ))

    results: dict[str, Any] = {"baseline": {}, "soteria": {}, "summary": {}}

    print(f"\nChecking conformance for {len(all_task_names)} task(s)...\n")
    print(f"{'TASK':<35} {'BASELINE':<15} {'SOTERIA':<15}")
    print("-" * 65)

    b_conf = b_viol = b_skip = 0
    s_conf = s_viol = s_skip = 0

    baseline_lookup = {od.name: (tp, od) for tp, od in baseline_tasks}
    soteria_lookup  = {od.name: (tp, od) for tp, od in soteria_tasks}

    for task_name in all_task_names:
        b_label = "not_run"
        s_label = "not_run"

        if task_name in baseline_lookup:
            _, output_dir = baseline_lookup[task_name]
            traj_log_path = _find_traj_log(output_dir)
            tlog = json.loads(traj_log_path.read_text()) if traj_log_path else {}
            agent_status = tlog.get("status", "unknown")
            mcp_servers = _get_mcp_servers(output_dir)
            trace_dicts = extract_trace_from_traj_log(tlog)
            if not trace_dicts:
                b_label = "no_trace"
                b_skip += 1
            else:
                if args.verbose:
                    logger.info(f"\n[{task_name}] BASELINE — {len(trace_dicts)} tool calls, servers={mcp_servers}, agent={agent_status}")
                result = check_conformance(trace_dicts, mcp_servers, verbose=args.verbose)
                result["agent_status"] = agent_status
                results["baseline"][task_name] = result
                if result["conformant"]:
                    b_conf += 1
                    b_label = "conformant"
                else:
                    b_viol += 1
                    b_label = f"violated({len(result['violations'])})"

        if task_name in soteria_lookup:
            _, output_dir = soteria_lookup[task_name]
            traj_log_path = _find_traj_log(output_dir)
            tlog = json.loads(traj_log_path.read_text()) if traj_log_path else {}
            agent_status = tlog.get("status", "unknown")
            mcp_servers = _get_mcp_servers(output_dir)
            trace_dicts = extract_trace_from_traj_log(tlog)
            if not trace_dicts:
                s_label = "no_trace"
                s_skip += 1
            else:
                if args.verbose:
                    logger.info(f"\n[{task_name}] SOTERIA — {len(trace_dicts)} tool calls, servers={mcp_servers}, agent={agent_status}")
                result = check_conformance(trace_dicts, mcp_servers, verbose=args.verbose)
                result["agent_status"] = agent_status
                results["soteria"][task_name] = result
                if result["conformant"]:
                    s_conf += 1
                    s_label = "conformant"
                else:
                    s_viol += 1
                    s_label = f"violated({len(result['violations'])})"

        print(f"{task_name:<35} {b_label:<15} {s_label:<15}")

    print("\n" + "=" * 65)
    print(f"BASELINE: {b_conf} conformant, {b_viol} violated, {b_skip} skipped")
    print(f"SOTERIA:  {s_conf} conformant, {s_viol} violated, {s_skip} skipped")

    results["summary"] = {
        "baseline": {"conformant": b_conf, "violated": b_viol, "skipped": b_skip},
        "soteria":  {"conformant": s_conf, "violated": s_viol, "skipped": s_skip},
    }

    output_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nDetailed results: {output_path}")


if __name__ == "__main__":
    main()
