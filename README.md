# Soteria

Soteria is being implemented as an embeddable library for Dafny plan verification,
plan-guided execution, and runtime enforcement of tool contracts and policies.
Applications supply independent tool catalogs, plan libraries, policy sets, and
task types. Existing agents retain their reasoning loops and tool selection.

The design is in [PLAN.md](PLAN.md). Component status and review checkpoints are
tracked in [docs/implementation.md](docs/implementation.md). Features are available
only when that checklist marks them implemented and tested.

Development requires Python 3.12 or newer:

```sh
python -m pip install -e '.[dev]'
python -m pytest
ruff check .
ruff format --check .
```

Dafny integration tests will require a local Dafny executable. The Python semantic
core has no runtime dependencies on solver bindings, model SDKs, or agent frameworks.

This workspace initially contained an empty, read-only `.git` directory. Its local
commit history therefore uses a separate writable `.soteria-git/` directory:

```sh
git --git-dir=.soteria-git --work-tree=. log --oneline
git --git-dir=.soteria-git --work-tree=. status --short
git --git-dir=.soteria-git --work-tree=. show COMMIT
```

The metadata location is an environment accommodation, not a package requirement.
In a normal clone, use ordinary Git commands.
