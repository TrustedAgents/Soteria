#!/usr/bin/env bash
# Soteria environment activation script.
# Source this before running any Soteria Python process.
#
# Sets LD_LIBRARY_PATH so nix-built z3 (and its libstdc++ dep) are found,
# WITHOUT breaking Dafny (which needs the system glibc).
# The Dafny driver in src/soteria/verify/dafny/driver.py already strips
# LD_LIBRARY_PATH from the subprocess environment it passes to dafny.
#
# NOTE: z3-solver is pinned to 4.15.4.0 which uses system-compatible glibc,
# so no nix library paths are required for z3 on most Linux distributions.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Tau2 data directory
export TAU2_DATA_DIR="${TAU2_DATA_DIR:-$SCRIPT_DIR/benchmarks/dependencies/tau2-bench/data}"

# .NET root for Dafny
export DOTNET_ROOT="${DOTNET_ROOT:-$HOME/.dotnet}"
export PATH="$DOTNET_ROOT:$DOTNET_ROOT/tools${PATH:+:$PATH}"

echo "[activate_env] LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-<unset>}"
echo "[activate_env] TAU2_DATA_DIR=$TAU2_DATA_DIR"
