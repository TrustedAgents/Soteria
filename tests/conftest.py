"""Shared pytest configuration and fixtures."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-api-tests", action="store_true", default=False,
        help="Run tests that require a live LLM API endpoint.",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-api-tests"):
        return  # don't skip anything
    skip = pytest.mark.skip(reason="Requires LLM API access (pass --run-api-tests to enable)")
    for item in items:
        if "requires_api" in item.keywords:
            item.add_marker(skip)
