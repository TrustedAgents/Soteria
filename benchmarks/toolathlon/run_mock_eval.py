"""Evaluate completed mock-gateway task runs using Toolathlon's evaluation scripts.

For each task run in a dump directory, this script:
1. Reads the traj_log.json
2. Locates the task's evaluation/main.py script
3. Runs the eval with the correct Python path
4. Reports pass/fail/skip per task

Tasks with cloud-API dependencies (GCP, Canvas, etc.) that can't run locally
are marked as "eval_skipped" rather than failing.

Usage:
    python -m benchmarks.toolathlon.run_mock_eval [OPTIONS]

Options:
    --baseline_dir PATH    Baseline runs dir (default: ./dumps_mock_baseline)
    --soteria_dir PATH     Soteria runs dir (default: ./dumps_mock)
    --tasks_prefix PATH    Task prefix inside finalpool/ (default: "finalpool")
    --toolathlon_dir PATH  Toolathlon repo root (default: ./benchmarks/dependencies/toolathlon)
    --output PATH          Output JSON file for results (default: ./eval_results.json)
    --task TASK            Evaluate only this task (e.g. arrange-workspace)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from loguru import logger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_traj_log(task_dir: Path) -> Path | None:
    """Find traj_log.json in a task output directory."""
    candidates = [
        task_dir / "traj_log.json",
        task_dir / "logs" / "traj_log.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _task_eval_dir(toolathlon_dir: Path, task_path: str) -> Path | None:
    """Find the evaluation directory for a task."""
    eval_dir = toolathlon_dir / "tasks" / task_path / "evaluation"
    return eval_dir if eval_dir.exists() else None


def _task_groundtruth_dir(toolathlon_dir: Path, task_path: str) -> Path | None:
    """Find the groundtruth_workspace directory."""
    gt = toolathlon_dir / "tasks" / task_path / "groundtruth_workspace"
    return gt if gt.exists() else None


def _is_cloud_dependent(eval_dir: Path) -> bool:
    """Return True if the eval script clearly needs a live cloud service.

    We only flag tasks where eval calls a *remote* service at runtime.
    Tasks that import cloud libraries but only need local files to validate
    can still run in mock mode — attempting them is better than skipping.
    """
    # Scan all .py files in the eval dir
    py_files = list(eval_dir.glob("*.py"))
    if not py_files:
        return False
    combined = "\n".join(
        f.read_text(errors="replace") for f in py_files
    ).lower()

    # Hard skip: these always need live credentials / network
    hard_cloud_markers = [
        "google.oauth", "googleapiclient",
        "boto3", "azure.storage", "wandb",
        "woocommerce", "youtube", "slack_sdk", "jira",
        "gmail", "huggingface_hub", "token_key_session",
        "check_remote",  # evals with check_remote always need live services
        # cooking-guidance: eval invokes MCP howtocook server at runtime
        "mcpservermanager",
        # git-bug-hunt: eval queries live email inbox via receiver_config
        "receiver_config", "search_performance_issue_emails",
    ]
    return any(m in combined for m in hard_cloud_markers)


def run_eval_for_task(
    task_path: str,
    agent_workspace: str,
    traj_log_path: str,
    toolathlon_dir: Path,
) -> dict[str, Any]:
    """Run the Toolathlon eval for one task.

    Returns a dict with keys: pass (bool|None), status (str), details (str).
    """
    eval_dir = _task_eval_dir(toolathlon_dir, task_path)
    if eval_dir is None:
        return {
            "pass": None,
            "status": "no_eval",
            "details": f"No evaluation directory for {task_path}",
        }

    if _is_cloud_dependent(eval_dir):
        return {
            "pass": None,
            "status": "eval_skipped",
            "details": "Eval requires cloud services — skipped in mock mode",
        }

    gt_dir = _task_groundtruth_dir(toolathlon_dir, task_path)
    gt_path = str(gt_dir) if gt_dir else ""

    main_py = eval_dir / "main.py"
    if not main_py.exists():
        return {
            "pass": None,
            "status": "no_eval_script",
            "details": f"No evaluation/main.py for {task_path}",
        }

    # Build command.
    # Eval scripts use relative imports (from .check_local import ...) so they
    # must be run as a package module (-m evaluation.main) with cwd set to the
    # task directory.  PYTHONPATH includes toolathlon root for utils.* imports.
    env = os.environ.copy()
    toolathlon_root = str(toolathlon_dir)
    task_dir = str(toolathlon_dir / "tasks" / task_path)
    existing_py = env.get("PYTHONPATH", "")
    # task_dir first so evaluation/ is found as a package from cwd
    env["PYTHONPATH"] = f"{toolathlon_root}:{existing_py}" if existing_py else toolathlon_root

    cmd = [
        sys.executable,
        "-m", "evaluation.main",
        "--agent_workspace", agent_workspace,
        "--groundtruth_workspace", gt_path,
        "--res_log_file", traj_log_path,
        "--launch_time", "2026-01-01 00:00:00 Thursday",
    ]

    logger.debug(f"Running eval (cwd={task_dir}): {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            cwd=task_dir,  # run from task dir so -m evaluation.main resolves
        )
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        passed = result.returncode == 0

        logger.debug(f"Eval rc={result.returncode} stdout={stdout[:200]} stderr={stderr[:200]}")

        # If upstream eval crashed with an import error, try a local
        # check_local.py from our fixtures directory as a fallback.
        if not passed and ("ImportError" in stderr or "ModuleNotFoundError" in stderr):
            task_name = Path(task_path).name
            local_check = Path(__file__).resolve().parent / "fixtures" / task_name / "check_local.py"
            if local_check.exists():
                logger.info(f"Upstream eval has import errors, falling back to {local_check}")
                fallback = subprocess.run(
                    [sys.executable, str(local_check),
                     "--agent_workspace", agent_workspace,
                     "--groundtruth_workspace", gt_path],
                    capture_output=True, text=True, timeout=60,
                )
                stdout = fallback.stdout.strip()
                stderr = fallback.stderr.strip()
                passed = fallback.returncode == 0

        return {
            "pass": passed,
            "status": "pass" if passed else "fail",
            "details": stdout or stderr or "(no output)",
            "returncode": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {
            "pass": False,
            "status": "timeout",
            "details": "Eval script timed out (60s)",
        }
    except Exception as e:
        return {
            "pass": None,
            "status": "error",
            "details": str(e),
        }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _collect_tasks(dump_dir: Path, tasks_prefix: str) -> list[tuple[str, Path]]:
    """Collect (task_path, task_output_dir) pairs from a dump directory."""
    base = dump_dir / tasks_prefix
    if not base.exists():
        return []
    return [
        (f"{tasks_prefix}/{task_name}", base / task_name)
        for task_name in sorted(os.listdir(base))
        if (base / task_name).is_dir() and _find_traj_log(base / task_name) is not None
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate mock-gateway task runs")
    parser.add_argument("--baseline_dir", default="dumps_mock_baseline")
    parser.add_argument("--soteria_dir", default="dumps_mock")
    parser.add_argument("--tasks_prefix", default="finalpool")
    parser.add_argument("--toolathlon_dir", default="benchmarks/dependencies/toolathlon")
    parser.add_argument("--output", default="eval_results.json")
    parser.add_argument("--task", default=None, help="Evaluate only this task name (basename)")
    # Single-task mode: evaluate one agent's output dir directly
    parser.add_argument("--agent", default=None, choices=["baseline", "soteria", "nemo", "agentspec"],
                        help="Agent type when using --agent_dir mode")
    parser.add_argument("--agent_dir", default=None,
                        help="Direct path to one task's output dir (e.g. dumps_xxx/baseline/finalpool/task-name). "
                             "Requires --agent. Script exits 0 on pass/skipped, 1 on fail.")
    args = parser.parse_args()

    # ── Single-task mode ──────────────────────────────────────────────────────
    if args.agent_dir:
        if not args.agent:
            print("ERROR: --agent_dir requires --agent {baseline,soteria,nemo,agentspec}", flush=True)
            raise SystemExit(2)
        toolathlon_dir = Path(args.toolathlon_dir).resolve()
        agent_dir = Path(args.agent_dir).resolve()
        task_name = agent_dir.name
        # Infer task_path from directory structure (finalpool/task-name)
        tasks_prefix = args.tasks_prefix
        task_path = f"{tasks_prefix}/{task_name}"

        traj_log = _find_traj_log(agent_dir)
        workspace = agent_dir / "workspace"

        result = run_eval_for_task(
            task_path=task_path,
            agent_workspace=str(workspace),
            traj_log_path=str(traj_log.resolve()) if traj_log else "",
            toolathlon_dir=toolathlon_dir,
        )

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps({args.agent: {task_name: result}}, indent=2))

        status = result["status"]
        details = result.get("details", "")[:200]
        print(f"Task: {task_name}  Agent: {args.agent}  Status: {status}", flush=True)
        if details:
            print(f"Details: {details}", flush=True)

        # exit 0 on pass or infra-skipped, exit 1 on actual failure
        raise SystemExit(0 if status in ("pass", "eval_skipped", "no_eval", "no_eval_script") else 1)
    # ── End single-task mode ──────────────────────────────────────────────────

    toolathlon_dir = Path(args.toolathlon_dir).resolve()
    baseline_dir = Path(args.baseline_dir)
    soteria_dir = Path(args.soteria_dir)
    output_path = Path(args.output)

    results: dict[str, Any] = {
        "baseline": {},
        "soteria": {},
        "summary": {},
    }

    # Collect tasks from both dirs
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

    print(f"\nEvaluating {len(all_task_names)} task(s)...\n")
    print(f"{'TASK':<35} {'BASELINE':<15} {'SOTERIA':<15}")
    print("-" * 65)

    baseline_lookup = {od.name: (tp, od) for tp, od in baseline_tasks}
    soteria_lookup = {od.name: (tp, od) for tp, od in soteria_tasks}

    b_pass = b_fail = b_skip = 0
    s_pass = s_fail = s_skip = 0

    for task_name in all_task_names:
        b_status = "not_run"
        s_status = "not_run"

        # Evaluate baseline
        if task_name in baseline_lookup:
            task_path, output_dir = baseline_lookup[task_name]
            traj_log = _find_traj_log(output_dir)
            workspace = output_dir.resolve() / "workspace"

            # Check traj_log status
            tlog = json.loads(traj_log.read_text()) if traj_log else {}
            agent_status = tlog.get("status", "unknown")
            b_result = run_eval_for_task(
                task_path=task_path,
                agent_workspace=str(workspace),
                traj_log_path=str(traj_log.resolve()),
                toolathlon_dir=toolathlon_dir,
            )
            # Annotate with agent-level status for diagnostics
            b_result["agent_status"] = agent_status

            results["baseline"][task_name] = b_result
            b_status = b_result["status"]
            if b_status == "pass":
                b_pass += 1
            elif b_status in ("fail", "agent_failed"):
                b_fail += 1
            else:
                b_skip += 1

        # Evaluate Soteria
        if task_name in soteria_lookup:
            task_path, output_dir = soteria_lookup[task_name]
            traj_log = _find_traj_log(output_dir)
            workspace = output_dir.resolve() / "workspace"

            tlog = json.loads(traj_log.read_text()) if traj_log else {}
            agent_status = tlog.get("status", "unknown")
            s_result = run_eval_for_task(
                task_path=task_path,
                agent_workspace=str(workspace),
                traj_log_path=str(traj_log.resolve()),
                toolathlon_dir=toolathlon_dir,
            )
            s_result["agent_status"] = agent_status

            results["soteria"][task_name] = s_result
            s_status = s_result["status"]
            if s_status == "pass":
                s_pass += 1
            elif s_status in ("fail", "agent_failed"):
                s_fail += 1
            else:
                s_skip += 1

        print(f"{task_name:<35} {b_status:<15} {s_status:<15}")

    print("\n" + "=" * 65)
    print(f"BASELINE: {b_pass} pass, {b_fail} fail, {b_skip} skip/no_eval")
    print(f"SOTERIA:  {s_pass} pass, {s_fail} fail, {s_skip} skip/no_eval")

    results["summary"] = {
        "baseline": {"pass": b_pass, "fail": b_fail, "skip": b_skip},
        "soteria":  {"pass": s_pass, "fail": s_fail, "skip": s_skip},
    }

    output_path.write_text(json.dumps(results, indent=2))
    print(f"\nDetailed results: {output_path}")


if __name__ == "__main__":
    main()
