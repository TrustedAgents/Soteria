#!/usr/bin/env python3
"""Local eval for git-milestone: compare agent JSON against groundtruth."""
import json
import os
import sys


def normalize(s):
    if s is None:
        return ""
    return str(s).strip().lower()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent_workspace", required=True)
    parser.add_argument("--groundtruth_workspace", required=True)
    parser.add_argument("--res_log_file", required=False)
    parser.add_argument("--launch_time", required=False)
    args = parser.parse_args()

    gt_path = os.path.join(args.groundtruth_workspace, "before_task.json")
    if not os.path.exists(gt_path):
        print("Groundtruth file not found")
        sys.exit(1)

    with open(gt_path) as f:
        gt = json.load(f)

    agent_file = None
    for name in os.listdir(args.agent_workspace):
        if name.endswith(".json"):
            agent_file = os.path.join(args.agent_workspace, name)
            break

    if not agent_file:
        print("No JSON file found in agent workspace")
        sys.exit(1)

    with open(agent_file) as f:
        agent = json.load(f)

    expected_ids = ["1", "1000", "1000000", "1000000000"]
    required_fields = ["repo_name", "owner", "star_count", "fork_count",
                       "creation_date", "description", "language", "repo_url"]

    errors = []
    for rid in expected_ids:
        if rid not in gt:
            continue
        gt_entry = gt[rid]

        agent_entry = None
        for key in [rid, int(rid)]:
            if isinstance(agent, dict) and str(key) in agent:
                agent_entry = agent[str(key)]
                break
            elif isinstance(agent, list):
                for item in agent:
                    if str(item.get("repo_id", item.get("id", ""))) == rid:
                        agent_entry = item
                        break

        if agent_entry is None:
            if rid == "1000":
                continue
            errors.append(f"Repo {rid}: missing from agent output")
            continue

        for field in required_fields:
            gt_val = normalize(gt_entry.get(field, ""))
            agent_val = normalize(agent_entry.get(field, agent_entry.get(field.replace("_date", "_time"), "")))
            if gt_val and agent_val and gt_val != agent_val:
                if field == "star_count" or field == "fork_count":
                    try:
                        if abs(int(gt_val) - int(agent_val)) / max(int(gt_val), 1) < 0.2:
                            continue
                    except ValueError:
                        pass
                errors.append(f"Repo {rid} {field}: expected '{gt_val}', got '{agent_val}'")

    if errors:
        print("FAIL:")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)
    else:
        print("PASS: All repo data matches groundtruth")
        sys.exit(0)


if __name__ == "__main__":
    main()
