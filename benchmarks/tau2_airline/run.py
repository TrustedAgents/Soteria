"""Freeze and run an original τ² base suite, preserving every attempt."""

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
import time
import traceback
from pathlib import Path

from soteria import settings
from soteria.interfaces.configuration import configuration_data
from soteria.language.values import thaw

from .bridge import make_engine, shared_engine
from .recording import Recorder, now, write_json

DEFAULT_DATA = Path("/home/mikedh/anchor/benchmarks/dependencies/tau2-bench/data")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(
    output,
    data_root,
    *,
    model,
    dafny,
    dotnet_root,
    continue_from=None,
    provider="openrouter",
    task_ids=None,
    subplans=False,
    uncommitted=False,
    temperature=0,
    review=False,
    domain_name="airline",
    anchor_benchmark=None,
    user_model=None,
    prefetch_records=False,
):
    """Freeze the source, the data and the settings of a run.

    ``task_ids`` limits the run to a sample of the base split. ``uncommitted``
    freezes the working tree as it is (tracked files and new files Git does not
    ignore) instead of requiring a clean commit; the revision is then marked.
    """
    from .transport import make_transport

    repo = Path(__file__).resolve().parents[2]
    if output.exists():
        raise ValueError("Preparation requires a new output directory")
    git = ["git", "--git-dir=" + str(repo / ".soteria-git"), "--work-tree=" + str(repo)]
    changed = subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    listing = [*git, "ls-files", "-z"]
    if changed and not uncommitted:
        raise ValueError("Commit source changes before freezing a run")
    if changed:
        # Ignored files, such as local credentials, are never part of the listing.
        listing += ["--cached", "--others", "--exclude-standard"]
        revision += "+uncommitted"
    source_files = [
        name
        for name in subprocess.check_output(listing).decode().split("\0")
        if name and (repo / name).is_file()
    ]
    from benchmarks.tau2_domains import domain as formal_domain

    spec = formal_domain(domain_name)
    domain = data_root / "tau2/domains" / domain_name
    tasks = json.loads((domain / "tasks.json").read_text())
    split = json.loads((domain / "split_tasks.json").read_text())["base"]
    selected = [t for t in tasks if t["id"] in split]
    if (
        not split
        or len(set(split)) != len(split)
        or {t["id"] for t in selected} != set(split)
        or len(selected) != len(split)
    ):
        raise ValueError("Base split must list distinct existing task IDs")
    if domain_name == "airline" and len(selected) != 50:
        raise ValueError("Expected the original 50-task airline base split")
    if task_ids is not None:
        unknown = sorted(set(task_ids) - {t["id"] for t in selected})
        if unknown or len(set(task_ids)) != len(task_ids) or not task_ids:
            raise ValueError(f"Tasks must be distinct members of the base split: {unknown}")
        selected = [t for t in selected if t["id"] in task_ids]
    if any((t.get("initial_state") or {}).get("message_history") for t in selected):
        raise ValueError("Initial evidence import is required for nonempty task histories")
    previous = None
    if continue_from is not None:
        continue_from = continue_from.resolve()
        verify_snapshot(continue_from)
        previous = json.loads((continue_from / "configuration.json").read_text())
        if (
            previous.get("domain", "airline") != domain_name
            or previous["model"] != model
            or previous.get("user_model", previous["model"]) != (user_model or model)
            or previous["task_ids"] != [t["id"] for t in selected]
        ):
            raise ValueError("Continuation must retain the same model and original task order")
    output.mkdir(parents=True)
    for name in source_files:
        if not name:
            continue
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / name, destination)
    shutil.copytree(domain, output / "inputs/tau2/domains" / domain_name)
    shutil.copytree(data_root / "tau2/user_simulator", output / "inputs/tau2/user_simulator")
    native_spec = importlib.util.find_spec("tau2")
    if native_spec is None:
        raise ValueError("Install native tau2 before preparing this benchmark")
    native_root = Path(native_spec.origin).parent
    shutil.copytree(
        native_root,
        output / "native-src/tau2",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    config = dict(
        format=f"soteria.tau2-{domain_name}.v1",
        domain=domain_name,
        created_at=now(),
        source_revision=revision,
        model=model,
        # The customer simulator's model; the planner's when not given.
        user_model=user_model or model,
        provider=provider,
        # The default endpoint; a base_url in the local settings replaces it.
        endpoint=make_transport(provider, "", save=None, model=model).endpoint,
        agent="refactored_soteria_plan_guided",
        subplans=subplans,
        review_messages=review,
        # Whether the host reads the records that results name before the planner decides.
        prefetch_records=prefetch_records,
        shared_engine=True,
        user_simulator="native_tau2",
        temperature=temperature,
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
        split="base" if task_ids is None else "base (sample)",
        task_ids=[t["id"] for t in selected],
        dafny=str(dafny),
        dotnet_root=str(dotnet_root),
        retry_policy="No HTTP or task retries; resume skips every previously started task",
        evaluation="Native reward by task basis, including applicable language assertions, plus independent actual-final-DB utility and formal trace audit",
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
        output / "soteria-configuration.json",
        thaw(configuration_data(make_engine(domain_name=domain_name).snapshot)),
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
    if anchor_benchmark is not None:
        origin = output / "policy-origin"
        origin.mkdir()
        upstream = Path(anchor_benchmark) / f"{domain_name}_specs.py"
        shutil.copy2(upstream, origin / upstream.name)
        coverage = repo / "benchmarks" / f"tau2_{domain_name}" / "COVERAGE.md"
        shutil.copy2(coverage, origin / coverage.name)
        write_json(
            origin / "provenance.json",
            dict(
                upstream=str(upstream.resolve()),
                upstream_sha256=digest(upstream),
                upstream_revision=subprocess.check_output(
                    ["git", "-C", str(upstream.parent), "rev-parse", "HEAD"],
                    text=True,
                ).strip(),
                coverage_sha256=digest(coverage),
                component=spec.policies.namespace,
                version=spec.policies.version,
                rules=[p.id for p in spec.policies.policies],
                applied_configuration_sha256=digest(output / "soteria-configuration.json"),
            ),
        )
    files = {
        str(p.relative_to(output)): digest(p)
        for folder in ("source", "native-src", "inputs", "policy-origin")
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


def credentials(key_file=None, provider="openrouter"):
    """The provider's key, with any base URL and routing headers of its settings entry.

    They come from the settings file when one exists: ``key_file``, else
    ``$SOTERIA_SETTINGS``, else the nearest ``.soteria/settings.json``. Without a
    file, the key is ``<PROVIDER>_API_KEY`` (``soteria.settings``).
    """
    return settings.connection(provider, path=key_file)


def native_environment(domain_name):
    if domain_name == "retail":
        from benchmarks.tau2_retail.native import environment
    elif domain_name == "airline":
        from .native import environment
    else:
        raise ValueError(f"Unknown native domain {domain_name!r}")
    return environment


def run_task(output, config, task, key):
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.user.user_simulator import UserSimulator

    from benchmarks.tau2_scoring import score_task

    from .agent import Agent

    domain_name = config.get("domain", "airline")
    environment = native_environment(domain_name)
    from .transport import ProviderError, make_transport, native_user_transport

    directory = output / "tasks" / task.id
    save = Recorder(directory)
    write_json(directory / "started.json", dict(time=now(), task_id=task.id, pid=os.getpid()))
    write_json(directory / "task.json", task.model_dump(mode="json"))
    data = output / "inputs/tau2/domains" / domain_name
    env = environment(data, save=save, domain_name="soteria_" + domain_name)
    model = make_transport(
        config.get("provider", "openrouter"),
        key,
        save=save,
        model=config["model"],
        token_limit=config["max_task_tokens"],
        max_output_tokens=config["max_output_tokens"],
        temperature=config.get("temperature", 0),
        reasoning_effort=config.get("reasoning_effort", "low"),
    )
    user_model = config.get("user_model", config["model"])
    # A customer simulator on another model gets its own transport and its own
    # usage; the planner's allowance then covers the planner alone.
    customer = (
        model
        if user_model == config["model"]
        else make_transport(
            config.get("provider", "openrouter"),
            key,
            save=save,
            model=user_model,
            token_limit=config["max_task_tokens"],
            max_output_tokens=config["max_output_tokens"],
            temperature=config.get("temperature", 0),
            reasoning_effort=config.get("reasoning_effort", "low"),
        )
    )
    engine = shared_engine if config.get("shared_engine") else make_engine
    agent = Agent(
        domain_name=domain_name,
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        engine=engine(config["dafny_timeout_seconds"], output / "backend-proofs", domain_name),
        transport=model,
        save=save,
        repair_limit=config["repair_limit"],
        subplans=config.get("subplans", False),
        review=config.get("review_messages", False),
        prefetch=config.get("prefetch_records", False),
    )
    # Neither task descriptions nor goldens are passed to the acting agent.
    user = UserSimulator(
        llm=user_model,
        instructions=str(task.user_scenario),
        tools=None,
        llm_args={"temperature": 0},
    )
    orchestrator = Orchestrator(
        domain="soteria_" + domain_name,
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
        with native_user_transport(customer):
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
        if customer is not model:
            write_json(directory / "user-usage.json", customer.metrics())
            customer.close()
        model.close()
    try:
        result.update(
            score_task(directory, directory, task, simulation, config, key, environment(data))
        )
        if simulation is not None and simulation.reward_info is not None:
            write_json(directory / "simulation.json", simulation.model_dump(mode="json"))
    except Exception as exc:
        result["evaluation_error"] = f"{type(exc).__name__}: {exc}"
        (directory / "evaluation-error.txt").write_text(traceback.format_exc())
    result["usage"] = model.metrics()
    if customer is not model:
        result["user_usage"] = customer.metrics()
    result["finished_at"] = now()
    write_json(directory / "result.json", result)
    return result


def execute(output, key_file):
    verify_snapshot(output)
    if Path(__file__).resolve().parents[2] != output / "source":
        raise ValueError(
            "Execute from the run's frozen source: cd RUN/source, then "
            "PYTHONPATH=src:../native-src python -m benchmarks.tau2_airline.run .. --execute"
        )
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

    domain_name = config.get("domain", "airline")
    environment = native_environment(domain_name)

    registry.register_domain(
        lambda solo_mode=False: environment(
            output / "inputs/tau2/domains" / domain_name,
            solo_mode=solo_mode,
            domain_name="soteria_" + domain_name,
        ),
        "soteria_" + domain_name,
    )
    tasks = {
        t["id"]: Task.model_validate(t)
        for t in json.loads(
            (output / "inputs/tau2/domains" / domain_name / "tasks.json").read_text()
        )
    }
    key = credentials(key_file, config.get("provider", "openrouter"))
    with (output / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(
            output / "process.json",
            dict(pid=os.getpid(), started_at=now(), source_revision=config["source_revision"]),
        )
        if config.get("shared_engine"):
            # Certify the plan library once, before the first task, so no task
            # waits for a certificate; the time is the run's, not a task's.
            from benchmarks.tau2_domains import domain

            started = time.monotonic()
            verifier = shared_engine(
                config["dafny_timeout_seconds"], output / "backend-proofs", domain_name
            )
            certified = verifier.prepare(domain(domain_name).task.id)
            write_json(
                output / "preparation.json",
                dict(seconds=round(time.monotonic() - started, 1), certified=certified),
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
    parser.add_argument("--domain", choices=("airline", "retail"), default="airline")
    parser.add_argument(
        "--anchor-benchmark",
        type=Path,
        help="Freeze upstream Anchor specs alongside the applied port",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--key-file",
        type=Path,
        help="settings file holding the provider's api_key "
        "(default: $SOTERIA_SETTINGS, else the nearest .soteria/settings.json)",
    )
    parser.add_argument("--model", default="openai/gpt-5.4-mini")
    parser.add_argument(
        "--user-model", help="the customer simulator's model (default: the planner's --model)"
    )
    parser.add_argument("--provider", choices=("openrouter", "portkey"), default="openrouter")
    parser.add_argument(
        "--tasks", help="comma-separated task IDs of the base split; default: entire base split"
    )
    parser.add_argument(
        "--subplans", action="store_true", help="offer the whole procedure library to the agent"
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="have the planner check a message before it is sent: a question against the "
        "records, a report of a write against the write's receipt",
    )
    parser.add_argument(
        "--prefetch-records",
        action="store_true",
        help="have the host read the records that results name (a profile after an identity "
        "lookup, the records a profile lists) before the planner decides",
    )
    parser.add_argument(
        "--uncommitted",
        action="store_true",
        help="freeze the working tree as it is; the revision is marked +uncommitted",
    )
    parser.add_argument(
        "--no-temperature",
        action="store_true",
        help="send no temperature, for a model that accepts only its default",
    )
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
            domain_name=args.domain,
            anchor_benchmark=args.anchor_benchmark,
            model=args.model,
            user_model=args.user_model,
            prefetch_records=args.prefetch_records,
            dafny=args.dafny,
            dotnet_root=args.dotnet_root,
            continue_from=args.continue_from,
            provider=args.provider,
            task_ids=args.tasks.split(",") if args.tasks else None,
            subplans=args.subplans,
            review=args.review,
            uncommitted=args.uncommitted,
            temperature=None if args.no_temperature else 0,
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
