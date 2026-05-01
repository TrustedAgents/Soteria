#!/usr/bin/env bash
# Soteria environment activation script.
# Source this before running any Soteria Python process.
#
# Sets LD_LIBRARY_PATH so nix-built z3 (and its libstdc++ dep) are found,
# WITHOUT breaking Dafny (which needs the system glibc).
# The Dafny driver in src/soteria/verify/dafny/driver.py already strips
# LD_LIBRARY_PATH from the subprocess environment it passes to dafny.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Nix gcc-15 libstdc++ (required by nix-built libz3.so)
NIX_GCC_LIB=/nix/store/fh5kkgxw6vby5c8747qificcbbalwcpf-gcc-15.2.0-lib/lib

# Nix z3 lib dir (has libz3.so.4.16)
NIX_Z3_LIB=/nix/store/rid2v77s5vfx9v1pp7w7v52zd738h97v-z3-4.16.0-lib/lib

# Nix zlib (libz.so.1) required by numpy, pandas, etc.
NIX_ZLIB=/nix/store/dgfnr7mgi1pa4nqpil1xqyyaywdf8bhg-zlib-1.3.2/lib

# Prepend nix lib paths (only if not already present)
_NIX_PATHS="$NIX_GCC_LIB:$NIX_Z3_LIB:$NIX_ZLIB"
case ":$LD_LIBRARY_PATH:" in
  *":$NIX_GCC_LIB:"*) ;;  # already present
  *) export LD_LIBRARY_PATH="$_NIX_PATHS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac

# Tau2 data directory
export TAU2_DATA_DIR="${TAU2_DATA_DIR:-$SCRIPT_DIR/benchmarks/dependencies/tau2-bench/data}"

# .NET root for Dafny
export DOTNET_ROOT="${DOTNET_ROOT:-$HOME/.dotnet}"
export PATH="$DOTNET_ROOT:$DOTNET_ROOT/tools${PATH:+:$PATH}"

echo "[activate_env] LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo "[activate_env] TAU2_DATA_DIR=$TAU2_DATA_DIR"
