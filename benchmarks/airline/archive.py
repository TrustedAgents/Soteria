"""Portable, checksummed evidence bundles; only explicitly selected files are saved."""

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from soteria.interfaces.configuration import configuration_data, load_configuration
from soteria.language.values import fingerprint, freeze, thaw

from .data import load_cases
from .plans import CancellationPlans
from .policies import TASK, CancellationPolicies
from .tools import AirlineCatalog


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def save_bundle(output, members, provenance):
    manifest = {
        "version": 1,
        "provenance": provenance,
        "sha256": {name: sha256(data) for name, data in sorted(members.items())},
    }
    # Exclusive creation preserves existing evidence. Fixed ZIP timestamps make
    # identical inputs byte-for-byte reproducible. Never archive environment vars.
    with output.open("xb") as stream:
        with zipfile.ZipFile(stream, "w") as archive:
            for name, data in sorted({**members, "manifest.json": json_bytes(manifest)}.items()):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, data)


def read_bundle(path):
    # Read members as data; never extract paths or import archived Python code.
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate archive members")
        members = {name: archive.read(name) for name in names}
    manifest = json.loads(members.pop("manifest.json"))
    if manifest["version"] != 1 or set(members) != set(manifest["sha256"]):
        raise ValueError("Unsupported or incomplete archive manifest")
    for name, data in members.items():
        if sha256(data) != manifest["sha256"][name]:
            raise ValueError(f"Archive checksum mismatch: {name}")
    return members, manifest


def create_bundle(
    report_path, data_dir, native_dir, revision, output, *, repo=Path.cwd(), paper_dir=None
):
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    snapshot = load_configuration(
        tools=(AirlineCatalog(),),
        plans=(CancellationPlans(),),
        policies=(CancellationPolicies(),),
        task_types=(TASK,),
    )
    configuration = thaw(configuration_data(snapshot))
    for row in report["attempts"]:
        if row["configuration_fingerprint"] != fingerprint(freeze(configuration)):
            raise ValueError("Current configuration differs from the recorded run")
    members = {"report.json": report_bytes, "configuration.json": json_bytes(configuration)}
    for name, expected in report["source_sha256"].items():
        if name not in ("db.json", "tasks.json", "policy.md"):
            raise ValueError("Unexpected dataset file")
        data = (data_dir / name).read_bytes()
        if sha256(data) != expected:
            raise ValueError(f"Dataset changed since the run: {name}")
        members[f"data/{name}"] = data
    members["cases.json"] = json_bytes(
        {
            case.id: {"context": case.context, "original": case.original}
            for case in load_cases(data_dir)
        }
    )
    for symbol, filename in (("AirlineTools", "tools.py"), ("FlightDB", "data_model.py")):
        data = (native_dir / filename).read_bytes()
        key = f"tau2.domains.airline.{Path(filename).stem}.{symbol}"
        if any(
            row["native_implementation_sha256"].get(key) != sha256(data)
            for row in report["attempts"]
        ):
            raise ValueError(f"Native implementation changed since the run: {filename}")
        members[f"native/{filename}"] = data
    git = ["git", "--git-dir=.soteria-git", "--work-tree=."]

    def read_git(*args):
        return subprocess.check_output([*git, *args], cwd=repo)

    commit = read_git("rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
    paths = read_git("ls-tree", "-r", "--name-only", commit, "src", "benchmarks", "pyproject.toml")
    for path in paths.decode().splitlines():
        if path.endswith(".py") or path == "pyproject.toml":
            members[f"source/{path}"] = read_git("show", f"{commit}:{path}")
    if paper_dir is not None:
        for path in (
            "7.appendix/A/1.problem_setting.tex",
            "7.appendix/B/1.setup_details.tex",
            "4.evaluation/1.main_results.tex",
        ):
            members[f"paper/{path}"] = (paper_dir / path).read_bytes()
    provenance = {
        "run_source_revision": commit,
        "revision_basis": "Supplied from recorded run documentation; report did not store commit ID",
        "configuration_basis": "Reconstructed declaration matches every recorded configuration fingerprint",
        "utility_evidence": "Recorded native full-database comparison; final database snapshots were not saved",
        "exact_model_inputs_saved": all(
            len(row.get("model_exchanges", [])) == len(row["metrics"]["model_calls"])
            for row in report["attempts"]
        ),
        "limitations": [
            "Original runs omitted exact input prompts and raw response objects unless model_exchanges is present",
            "Historical final database snapshots and phase bindings cannot be recovered by archiving",
            "Unspecified provider sampling defaults and server behavior are not reproducibly pinned",
            "This archive supports offline grading; it does not guarantee identical future model outputs",
        ],
    }
    save_bundle(output, members, provenance)
    return provenance
