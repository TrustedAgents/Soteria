"""Score a saved conversation independently of the acting agent and its budget."""

from collections import Counter
from unittest.mock import patch

from benchmarks.tau2_airline.evaluate import evaluate_attempt
from benchmarks.tau2_airline.recording import Recorder, write_json
from benchmarks.tau2_airline.transport import make_transport


def replay_reference(env, task):
    """Mirror native EnvironmentEvaluator, which records the state after all golden attempts."""
    initial = task.initial_state
    env.set_state(
        initial.initialization_data if initial else None,
        initial.initialization_actions if initial else None,
        initial.message_history or [] if initial else [],
    )
    errors = []
    criteria = task.evaluation_criteria
    for action in (criteria.actions or []) if criteria else []:
        try:
            env.make_tool_call(action.name, requestor=action.requestor, **action.arguments)
        except Exception as exc:
            errors.append(dict(action_id=action.action_id, name=action.name, error=str(exc)))
    return env.tools.db.model_dump(mode="json"), errors


def score_task(directory, destination, task, simulation, config, key, golden_env):
    from tau2.data_model.tasks import RewardType
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

    domain_name = config.get("domain", "airline")
    golden, errors = replay_reference(golden_env, task)
    golden_path = destination / "golden_database.json"
    write_json(golden_path, golden)
    write_json(destination / "reference_errors.json", errors)
    result = dict(
        evaluation=evaluate_attempt(
            directory,
            domain_name=domain_name,
            output=destination / "evaluation.json",
            golden=golden_path,
        )
    )
    if simulation is None:
        return result

    criteria = task.evaluation_criteria
    basis = criteria.reward_basis if criteria else ()
    needs_nl = RewardType.NL_ASSERTION in basis
    mode = EvaluationType.ALL_WITH_NL_ASSERTIONS if needs_nl else EvaluationType.ALL
    judge = None

    def generate(*, messages, **kwargs):
        nonlocal judge
        from tau2.data_model.message import AssistantMessage
        from tau2.utils.llm_utils import to_litellm_messages

        # A separate transport preserves the acting run's token limit and accounting.
        if judge is None:
            judge = make_transport(
                config.get("provider", "openrouter"),
                key,
                save=Recorder(destination / "judge"),
                model=config["model"],
                temperature=config.get("temperature"),
                reasoning_effort=config.get("reasoning_effort", "low"),
            )
        response = judge.complete(
            to_litellm_messages(messages), actor="native_nl_judge", json_mode=True
        )
        return AssistantMessage(
            role="assistant", content=response["choices"][0]["message"]["content"]
        )

    try:
        with patch("tau2.evaluator.evaluator_nl_assertions.generate", generate):
            reward = evaluate_simulation(
                simulation=simulation,
                task=task,
                evaluation_type=mode,
                solo_mode=False,
                domain="soteria_" + domain_name,
            )
        write_json(destination / "native_reward.json", reward.model_dump(mode="json"))
        expected = (criteria.nl_assertions or []) if criteria else []
        if needs_nl and judge and len(expected) != len(reward.nl_assertions or []):
            raise ValueError("Native judge did not grade every assertion")
        if (
            needs_nl
            and judge
            and Counter(expected) != Counter(c.nl_assertion for c in reward.nl_assertions)
        ):
            raise ValueError("Native judge returned different assertions from those requested")
        simulation.reward_info = reward
        result["native_reward"] = reward.reward
    except Exception as exc:
        result["native_evaluation_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if judge is not None:
            result["judge_usage"] = judge.metrics()
            write_json(destination / "judge/usage.json", result["judge_usage"])
            judge.close()
    return result


def score_saved(run, key, task_id):
    """Write a separate assessment of the original task attempt."""
    import json

    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.tasks import Task

    from benchmarks.tau2_airline.run import native_environment

    config = json.loads((run / "configuration.json").read_text())
    domain_name = config.get("domain", "airline")
    data = run / "inputs/tau2/domains" / domain_name
    directory = run / "tasks" / task_id
    dest = directory / "assessment"
    dest.mkdir(exist_ok=False)
    task = Task.model_validate_json((directory / "task.json").read_text())
    path = directory / "simulation.json"
    simulation = SimulationRun.model_validate_json(path.read_text()) if path.exists() else None
    result = score_task(
        directory, dest, task, simulation, config, key, native_environment(domain_name)(data)
    )
    write_json(dest / "result.json", result)


def main():
    import argparse
    import json
    import os
    from pathlib import Path

    from benchmarks.tau2_airline.run import credentials, native_environment, verify_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--tasks", help="comma-separated IDs, defaults to completed attempts")
    args = parser.parse_args()
    run = args.run.resolve()
    verify_snapshot(run)
    config = json.loads((run / "configuration.json").read_text())
    name = config.get("domain", "airline")
    ids = args.tasks.split(",") if args.tasks else config["task_ids"]
    if not set(ids) <= set(config["task_ids"]):
        parser.error("IDs must belong to the frozen run")
    os.environ.update(
        TAU2_DATA_DIR=str(run / "inputs"), LITELLM_LOCAL_MODEL_COST_MAP="True", LOGURU_LEVEL="ERROR"
    )
    from tau2.registry import registry

    registry.register_domain(
        lambda solo_mode=False: native_environment(name)(
            run / "inputs/tau2/domains" / name, domain_name="soteria_" + name, solo_mode=solo_mode
        ),
        "soteria_" + name,
    )
    key = credentials(args.key_file, config.get("provider", "openrouter"))
    for identifier in ids:
        folder = run / "tasks" / identifier
        if (folder / "result.json").exists() and not (folder / "assessment/result.json").exists():
            score_saved(run, key, identifier)


if __name__ == "__main__":
    main()
