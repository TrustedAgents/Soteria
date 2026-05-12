#!/usr/bin/env python3
"""Convert old-format trace files (with str-repr tool results) to new format.

Re-executes each tool call using the saved arguments to obtain proper
Python objects, then re-serializes with ``__type__`` metadata.

Usage:
    python convert_old_traces.py <input.json> [--output <output.json>]
"""

import argparse
import json
from pathlib import Path

from loguru import logger

from soteria.utils.compile import ToolRegistry
from tools import setup_airline_tools
from llm_judge_baseline import (
    execute_tool, _json_default, DomainConfig, DOMAIN_SETUP,
)


def convert_file(input_path: str, output_path: str | None = None) -> None:
    input_p = Path(input_path)
    with open(input_p) as f:
        data = json.load(f)

    # Set up tool registry to re-execute tools
    tool_registry = ToolRegistry()
    _, reset_db = setup_airline_tools(tool_registry)

    trajectories = data.get("trajectories", [])
    if not trajectories:
        logger.error(f"No trajectories in {input_path}")
        return

    converted = 0
    failed = 0

    for traj in trajectories:
        history = traj.get("history", [])
        reset_db()  # fresh DB state per task

        for h in history:
            action = h["action"]
            args = h.get("args", {})
            old_result = h["result"]

            # Skip error results
            if isinstance(old_result, str) and old_result.startswith("ERROR:"):
                continue

            # Skip if already converted (has __type__)
            if isinstance(old_result, dict) and "__type__" in old_result:
                continue

            # Re-execute the tool to get a proper Python object
            if action not in tool_registry.defs:
                logger.warning(f"Task {traj['task_id']}: unknown tool '{action}', skipping")
                failed += 1
                continue

            result, error = execute_tool(tool_registry, action, args)
            if error:
                logger.warning(
                    f"Task {traj['task_id']}: re-execution of {action} failed: {error}"
                )
                failed += 1
                continue

            # Replace the string result with the proper object
            # (will be serialized with __type__ by _json_default)
            h["result"] = result
            converted += 1

    logger.info(f"Converted {converted} results, {failed} failed")

    # Write output
    if output_path is None:
        output_path = str(input_p.with_stem(input_p.stem + "_converted"))
    with open(output_path, "w") as f:
        json.dump(data, f, default=_json_default, indent=2)
    logger.info(f"Saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert old trace format to new")
    parser.add_argument("input", help="Input JSON file with old-format traces")
    parser.add_argument("--output", "-o", default=None, help="Output path (default: input_converted.json)")
    args = parser.parse_args()
    convert_file(args.input, args.output)
