"""Shared pytest configuration and fixtures."""

import shutil
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-api-tests", action="store_true", default=False,
        help="Run tests that require a live LLM API endpoint.",
    )


def _tau2_available() -> bool:
    """Return True if tau2-bench is importable or TAU2_DATA_DIR is set."""
    import os
    if os.environ.get("TAU2_DATA_DIR"):
        return True
    try:
        import tau2  # noqa: F401
        return True
    except ImportError:
        return False


def _dafny_available() -> bool:
    """Return True if the dafny binary is on PATH."""
    return shutil.which("dafny") is not None


def pytest_collection_modifyitems(config, items):
    skip_api = pytest.mark.skip(reason="Requires LLM API access (pass --run-api-tests to enable)")
    skip_tau2 = pytest.mark.skip(reason="Requires tau2-bench submodule (set TAU2_DATA_DIR or install tau2)")
    skip_dafny = pytest.mark.skip(reason="Requires dafny binary on PATH")

    tau2_ok = _tau2_available()
    dafny_ok = _dafny_available()

    for item in items:
        if "requires_api" in item.keywords and not config.getoption("--run-api-tests"):
            item.add_marker(skip_api)
        if "requires_tau2" in item.keywords and not tau2_ok:
            item.add_marker(skip_tau2)
        if "requires_dafny" in item.keywords and not dafny_ok:
            item.add_marker(skip_dafny)
