"""Freeze and run the full original airline suite, preserving every attempt."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

from soteria.interfaces.configuration import configuration_data
from soteria.language.values import thaw

from .bridge import make_engine
from .recording import Recorder, now, write_json

DEFAULT_DATA = Path("/home/mikedh/anchor/benchmarks/dependencies/tau2-bench/data")
DEFAULT_KEY_FILE = Path("/home/mikedh/anchor/.soteria/settings.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(output, data_root, *, model, dafny, dotnet_root, continue_from=None):
    repo = Path(__file__).resolve().parents[2]
    if output.exists():
        raise ValueError("Preparation requires a new output directory")
    git = ["git", "--git-dir=" + str(repo / ".soteria-git"), "--work-tree=" + str(repo)]
    changed = subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
    if changed:
        raise ValueError("Commit source changes before freezing a run")
    source_files = subprocess.check_output([*git, "ls-files", "-z"]).decode().split("\0")
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    domain = data_root / "tau2/domains/airline"
    tasks = json.loads((domain / "tasks.json").read_text())
    split = json.loads((domain / "split_tasks.json").read_text())["base"]
    selected = [t for t in tasks if t["id"] in split]
    if len(selected) != 50 or len(set(split)) != 50:
        raise ValueError("Expected the original 50-task airline base split")
    if any((t.get("initial_state") or {}).get("message_history") for t in selected):
        raise ValueError("Initial evidence import is required for nonempty task histories")
    previous = None
    if continue_from is not None:
        continue_from = continue_from.resolve()
        verify_snapshot(continue_from)
        previous = json.loads((continue_from / "configuration.json").read_text())
        if previous["model"] != model or previous["task_ids"] != [t["id"] for t in selected]:
            raise ValueError("Continuation must retain the same model and original task order")
    output.mkdir(parents=True)
    for name in source_files:
        if not name:
            continue
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / name, destination)
    shutil.copytree(domain, output / "inputs/tau2/domains/airline")
    shutil.copytree(data_root / "tau2/user_simulator", output / "inputs/tau2/user_simulator")
    spec = importlib.util.find_spec("tau2")
    if spec is None:
        raise ValueError("Install native tau2 before preparing this benchmark")
    native_root = Path(spec.origin).parent
    shutil.copytree(
        native_root,
        output / "native-src/tau2",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    config = dict(
        format="soteria.tau2-airline.v1",
        created_at=now(),
        source_revision=revision,
        model=model,
        provider="openrouter",
        endpoint="https://openrouter.ai/api/v1/chat/completions",
        agent="refactored_soteria_plan_guided",
        user_simulator="native_tau2",
        temperature=0,
        reasoning_effort="low",
        max_output_tokens=4096,
        max_task_tokens=250000,
        max_steps=100,
        max_errors=10,
        repair_limit=8,
        dafny_timeout_seconds=60,
        task_timeout_seconds=3600,
        max_consecutive_errors=3,
        trials=1,
        seed=42,
        split="base",
        task_ids=[t["id"] for t in selected],
        dafny=str(dafny),
        dotnet_root=str(dotnet_root),
        retry_policy="No HTTP or task retries; resume skips every previously started task",
        evaluation="Native ALL plus independent actual-final-DB utility and 29-specification trace audit",
    )
    write_json(output / "configuration.json", config)
    inherited = {}
    if previous is not None:
        with (continue_from / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for identifier in config["task_ids"]:
                original = continue_from / "tasks" / identifier
                if original.exists():
                    shutil.copytree(original, output / "tasks" / identifier)
                    inherited[identifier] = dict(
                        run=str(continue_from),
                        source_revision=previous["source_revision"],
                        manifest_sha256=digest(continue_from / "manifest.json"),
                    )
        write_json(
            output / "inherited-attempts.json",
            dict(
                attempts=inherited,
                note="Mixed implementation revisions; inherited attempts are retained, never rerun. Report cohorts separately.",
            ),
        )
    write_json(
        output / "soteria-configuration.json", thaw(configuration_data(make_engine().snapshot))
    )
    write_json(
        output / "dependencies.json",
        dict(
            python=sys.version,
            executable=sys.executable,
            packages={
                d.metadata["Name"]: d.version
                for d in importlib.metadata.distributions()
                if d.metadata.get("Name")
            },
        ),
    )
    files = {
        str(p.relative_to(output)): digest(p)
        for folder in ("source", "native-src", "inputs")
        for p in sorted((output / folder).rglob("*"))
        if p.is_file()
    }
    for name in ("configuration.json", "soteria-configuration.json", "dependencies.json"):
        files[name] = digest(output / name)
    if inherited:
        files["inherited-attempts.json"] = digest(output / "inherited-attempts.json")
    write_json(output / "manifest.json", dict(created_at=now(), files=files))
    return config


def verify_snapshot(output):
    manifest = json.loads((output / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        path = output / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError("Frozen run input changed: " + name)


def api_key(key_file):
    value = os.environ.get("OPENROUTER_API_KEY")
    if not value:
        value = json.loads(key_file.read_text())["providers"]["openrouter"]["api_key"]
    if not isinstance(value, str) or not value:
        raise ValueError("OpenRouter API key unavailable")
    return value


def run_task(output, config, task, key):
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.user.user_simulator import UserSimulator

    from .agent import Agent
    from .evaluate import evaluate_attempt
    from .native import environment
    from .transport import OpenRouter, ProviderError, native_user_transport

    directory = output / "tasks" / task.id
    save = Recorder(directory)
    write_json(directory / "started.json", dict(time=now(), task_id=task.id, pid=os.getpid()))
    write_json(directory / "task.json", task.model_dump(mode="json"))
    data = output / "inputs/tau2/domains/airline"
    env = environment(data, save=save, domain_name="soteria_airline")
    model = OpenRouter(
        api_key=key,
        save=save,
        model=config["model"],
        token_limit=config["max_task_tokens"],
        max_output_tokens=config["max_output_tokens"],
    )
    agent = Agent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        engine=make_engine(config["dafny_timeout_seconds"]),
        transport=model,
        save=save,
        repair_limit=config["repair_limit"],
    )
    # Neither task descriptions nor goldens are passed to the acting agent.
    user = UserSimulator(
        llm=config["model"],
        instructions=str(task.user_scenario),
        tools=None,
        llm_args={"temperature": 0},
    )
    orchestrator = Orchestrator(
        domain="soteria_airline",
        agent=agent,
        user=user,
        environment=env,
        task=task,
        max_steps=config["max_steps"],
        max_errors=config["max_errors"],
        seed=config["seed"],
        timeout=config["task_timeout_seconds"],
        validate_communication=True,
    )
    result = dict(task_id=task.id, status="error", started_at=now(), provider_error=False)
    simulation = None
    try:
        with native_user_transport(model):
            simulation = orchestrator.run()
        simulation.policy = env.get_policy()
        write_json(directory / "simulation.json", simulation.model_dump(mode="json"))
        result.update(status="completed", termination_reason=simulation.termination_reason.value)
    except Exception as exc:
        result.update(
            error_type=type(exc).__name__,
            error=str(exc),
            provider_error=isinstance(exc, ProviderError),
        )
        (directory / "error.txt").write_text(traceback.format_exc())
    finally:
        # Preserve actual state before any evaluator constructs independent DBs.
        write_json(directory / "final_database.json", env.tools.db.model_dump(mode="json"))
        write_json(
            directory / "trajectory.json",
            [m.model_dump(mode="json") for m in getattr(orchestrator, "trajectory", [])],
        )
        agent.bridge.checkpoint()
        write_json(directory / "usage.json", model.metrics())
        model.close()
    try:
        golden = environment(data)
        initial = task.initial_state
        golden.set_state(
            initial.initialization_data if initial else None,
            initial.initialization_actions if initial else None,
            initial.message_history or [] if initial else [],
        )
        for action in task.evaluation_criteria.actions or []:
            golden.make_tool_call(action.name, requestor=action.requestor, **action.arguments)
        write_json(directory / "golden_database.json", golden.tools.db.model_dump(mode="json"))
        if simulation is not None:
            native_score = evaluate_simulation(
                simulation=simulation,
                task=task,
                evaluation_type=EvaluationType.ALL,
                solo_mode=False,
                domain="soteria_airline",
            )
            simulation.reward_info = native_score
            write_json(directory / "simulation.json", simulation.model_dump(mode="json"))
            result["native_reward"] = native_score.reward
        result["evaluation"] = evaluate_attempt(directory)
    except Exception as exc:
        result["evaluation_error"] = f"{type(exc).__name__}: {exc}"
        (directory / "evaluation-error.txt").write_text(traceback.format_exc())
    result["usage"] = model.metrics()
    result["finished_at"] = now()
    write_json(directory / "result.json", result)
    return result


def execute(output, key_file):
    verify_snapshot(output)
    if Path(__file__).resolve().parents[2] != output / "source":
        raise ValueError("Execute from the frozen source directory; see documentation")
    config = json.loads((output / "configuration.json").read_text())
    os.environ.update(
        TAU2_DATA_DIR=str(output / "inputs"),
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        LOGURU_LEVEL="ERROR",
        SOTERIA_DAFNY=config["dafny"],
        DOTNET_ROOT=config["dotnet_root"],
    )
    # Import native modules only after setting their data root.
    from tau2.data_model.tasks import Task
    from tau2.registry import registry

    from .native import environment

    registry.register_domain(
        lambda solo_mode=False: environment(
            output / "inputs/tau2/domains/airline",
            solo_mode=solo_mode,
            domain_name="soteria_airline",
        ),
        "soteria_airline",
    )
    tasks = {
        t["id"]: Task.model_validate(t)
        for t in json.loads((output / "inputs/tau2/domains/airline/tasks.json").read_text())
    }
    key = api_key(key_file)
    with (output / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(
            output / "process.json",
            dict(pid=os.getpid(), started_at=now(), source_revision=config["source_revision"]),
        )
        consecutive_errors = 0
        for identifier in config["task_ids"]:
            if (output / "STOP").exists():
                write_json(
                    output / "progress.json",
                    dict(
                        state="stopped_at_task_boundary", next_task_id=identifier, updated_at=now()
                    ),
                )
                return
            directory = output / "tasks" / identifier
            if directory.exists():
                if (
                    not (directory / "result.json").exists()
                    and not (directory / "interrupted.json").exists()
                ):
                    write_json(
                        directory / "interrupted.json",
                        dict(
                            detected_at=now(),
                            note="Previously started attempt preserved and skipped; no automatic rerun",
                        ),
                    )
                print(f"skip task={identifier}: existing attempt", flush=True)
                continue
            write_json(
                output / "progress.json",
                dict(state="running", task_id=identifier, pid=os.getpid(), updated_at=now()),
            )
            print(f"start task={identifier}", flush=True)
            result = run_task(output, config, tasks[identifier], key)
            print(
                json.dumps(
                    {
                        k: result.get(k)
                        for k in (
                            "task_id",
                            "status",
                            "termination_reason",
                            "error_type",
                            "native_reward",
                            "usage",
                        )
                    }
                ),
                flush=True,
            )
            consecutive_errors = consecutive_errors + 1 if result["status"] == "error" else 0
            if result["provider_error"] or consecutive_errors >= config["max_consecutive_errors"]:
                write_json(
                    output / "progress.json",
                    dict(state="stopped_after_errors", task_id=identifier, updated_at=now()),
                )
                return
        write_json(output / "progress.json", dict(state="finished", updated_at=now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--model", default="openai/gpt-5.4-mini")
    parser.add_argument(
        "--continue-from",
        type=Path,
        help="Preserve already-started attempts from a prior immutable run",
    )
    parser.add_argument("--dafny", type=Path, default=Path("/home/mikedh/dafny/dafny/dafny"))
    parser.add_argument("--dotnet-root", type=Path, default=Path("/home/mikedh/.dotnet"))
    args = parser.parse_args()
    output = args.output.resolve()
    if args.prepare:
        config = prepare(
            output,
            args.data_root,
            model=args.model,
            dafny=args.dafny,
            dotnet_root=args.dotnet_root,
            continue_from=args.continue_from,
        )
        print(
            json.dumps(
                dict(
                    output=str(output),
                    tasks=len(config["task_ids"]),
                    model=config["model"],
                    source_revision=config["source_revision"],
                )
            )
        )
    else:
        execute(output, args.key_file)


if __name__ == "__main__":
    main()
