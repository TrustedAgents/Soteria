"""Shim for editable installs (pip install -e .).

All configuration lives in pyproject.toml.  This file exists only for
compatibility with older pip versions that require setup.py for
editable installs.
"""
from setuptools import setup

setup()
