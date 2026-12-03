"""Does the verifier's feedback steer the planner? A small live test (GPT-5.4 mini via Portkey).

In a saved task context the customer confirms a request, a scripted wrong plan is
proposed and rejected, and the planner is then asked, with the agent's own
prompt, for its next decision, for up to three rounds. ``variant`` is "as-is"
(the feedback the agent gives today: rule, line, no plan text) or "with-plan"
(the same plus the rejected plan with line numbers).
"""
import json
import sys
import time

sys.path.insert(0, "/tmp/claude-1005/-home-mikedh-Soteria/7c08f45a-1ea7-4f4e-9eb2-f7e3e26fab6b/scratchpad/probe")
from probe import RUN, Probe  # noqa: E402

from benchmarks.tau2_airline import agent as agent_module  # noqa: E402
from benchmarks.tau2_airline.recording import read_journal  # noqa: E402
from benchmarks.tau2_airline.bridge import shared_engine  # noqa: E402
from benchmarks.tau2_airline.transport import make_transport  # noqa: E402
from soteria.settings import connection  # noqa: E402

OUT = "/tmp/claude-1005/-home-mikedh-Soteria/7c08f45a-1ea7-4f4e-9eb2-f7e3e26fab6b/scratchpad/probe"
CONFIG = json.loads((RUN / "configuration.json").read_text())


def numbered(source):
    return "\n".join(f"{n}: {line}" for n, line in enumerate(source.rstrip().splitlines(), 1))


def scenario(task, label, user, wrong, variant, rounds=3):
    probe = Probe(task)
    journal = []
    transport = make_transport(
        "portkey", connection("portkey"), save=lambda kind, value: journal.append((kind, value)),
        model=CONFIG["model"], temperature=None, reasoning_effort="low", token_limit=120000,
    )
    agent = agent_module.Agent(
        tools=probe.env.get_tools(), domain_policy=probe.env.get_policy(), engine=shared_engine(60),
        transport=transport, save=lambda kind, value: journal.append((kind, value)), subplans=True,
    )
    agent.bridge = probe.bridge  # The restored session, with the saved history.
    state = agent_module.State()
    for row in read_journal(probe.directory / "journal.jsonl"):
        if row["kind"] == "conversation":
            state.conversation.append(row["value"])
        elif row["kind"] == "agent_evidence":
            state.events.append(row["value"])
    state.conversation.append(dict(role="user", content=user))
    record = dict(task=task, label=label, variant=variant, user=user, wrong=wrong, rounds=[])
    first = probe.propose("scripted wrong plan", source=wrong)
    assert first["verdict"] == "rejected", first
    feedback = dict(first["feedback"])
    record["first_feedback"] = feedback
    if variant == "with-plan":
        feedback = {**feedback, "rejected_plan": numbered(wrong)}
    outcome = "no fix in %d rounds" % rounds
    for number in range(1, rounds + 1):
        view = probe.bridge.view()
        started = time.time()
        response = transport.complete(agent.prompt(state, view, feedback), actor="agent", json_mode=True)
        text = response["choices"][0]["message"]["content"]
        step = dict(round=number, seconds=round(time.time() - started, 1), decision=text)
        record["rounds"].append(step)
        try:
            choice = json.loads(text)
            keys = set(choice)
            if keys == {"message"}:
                step["kind"] = "message"
                outcome = "message"
                break
            if keys == {"plan_source"} or keys == {"plan_id", "bindings"}:
                proposal = dict(source=choice["plan_source"]) if "plan_source" in choice else dict(plan_id=choice["plan_id"], bindings=choice["bindings"])
                step["kind"] = "plan_source" if "plan_source" in choice else "plan_id"
                attempt = probe.propose(f"repair round {number}", **proposal)
                if attempt["verdict"] == "not accepted":
                    feedback = {"error": attempt["error"]}
                    step["verdict"] = "not accepted: " + attempt["error"][:200]
                    continue
                step["verdict"] = attempt["verdict"]
                step["verify_seconds"] = attempt["seconds"]
                if attempt["verdict"] == "proved":
                    probe.run(attempt)
                    step["run"] = [(s.get("tool"), s.get("monitor"), s.get("status")) for s in attempt["steps"]]
                    step["end"] = attempt.get("end")
                    step["db_matches_golden"] = attempt.get("db_matches_golden")
                    outcome = "proved plan"
                    break
                feedback = dict(attempt["feedback"])
                step["failures"] = [(f.get("subject"), f.get("source_line")) for f in feedback["failures"]]
                if variant == "with-plan" and "source" in proposal:
                    feedback["rejected_plan"] = numbered(proposal["source"])
            elif keys == {"retrieve"}:
                step["kind"] = "retrieve"
                retrieved = {"selection": choice["retrieve"], "value": agent.retrieve(choice["retrieve"], state)}
                state.retrieved.append(retrieved)
                feedback = {"retrieved": retrieved}
            else:
                step["kind"] = "other"
                feedback = {"error": "ValueError: Use one documented decision form"}
        except (ValueError, TypeError, KeyError) as exc:
            step["kind"] = "invalid"
            feedback = {"error": f"{type(exc).__name__}: {exc}"}
    record["outcome"] = outcome
    record["usage"] = transport.metrics()
    transport.close()
    return record


if __name__ == "__main__":
    from scenarios import SCENARIOS

    variants = sys.argv[1].split(",")
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    results = []
    for variant in variants:
        for key, (task, label, user, wrong) in SCENARIOS.items():
            if only and key not in only:
                continue
            record = scenario(task, label, user, wrong, variant)
            record["key"] = key
            results.append(record)
            last = record["rounds"][-1]
            print(f"[{variant}] {key} {label}: {record['outcome']} after {len(record['rounds'])} round(s); "
                  f"tokens {record['usage']['prompt_tokens']}/{record['usage']['completion_tokens']}", flush=True)
            for step in record["rounds"]:
                print(f"     round {step['round']}: {step.get('kind')} {step.get('verdict', '')} {step.get('failures', '')} "
                      f"{step.get('run', '')} {step.get('end', '')}", flush=True)
                print("        " + " ".join(step["decision"].split())[:700], flush=True)
            json.dump(results, open(f"{OUT}/repair-{'-'.join(variants)}.json", "w"), indent=1, default=str)
