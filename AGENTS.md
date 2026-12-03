# Working on Soteria

Soteria is a Python library that verifies hierarchical agent plans with Dafny,
guides an existing agent through the remaining plan, and checks every actual tool
call against tool contracts and policies. This file describes how the repository
is organized and the conventions code in it follows. The developer manual in
[docs/dev-manual](docs/dev-manual/README.md) explains the concepts and interfaces.

## Repository layout

```
src/soteria/            the library (no runtime dependencies)
  __init__.py           public API for hosts: Soteria, Session, interface types
  authoring.py          public API for writing plans, contracts and specifications
  engine.py             Soteria: composition root (configuration, verifier, executor)
  settings.py           where a host finds a provider's API key
  telemetry.py          token accounting across attempts
  interfaces/           application-supplied declarations: tools, plans, policies,
                        task types, provenance requirements; configuration snapshots
  language/             plan IR: types, immutable values, expressions, plans, the
                        restricted-Python parser, validation, scoped compilation,
                        canonical encoding, substitution, closure analysis of formulas
  runtime/              sessions, call events, checks, decisions, evidence and
                        provenance, historical reconciliation, checkpoints and replay
  guidance/             frontier tracking (machine, tracker), next-action options,
                        budgeted rendering, retrieval, residual plan views
  verification/         VerificationService, reports, modular summaries, reachability
    dafny/              Dafny program generation for expressions, traces and plans;
                        the Dafny process runner
  planning/             plan catalog views and focused plan repair (patches)
  adapters/             executors that bind tool definitions to callables
  agent/                optional reference agent: decision protocol, loop, prompting
examples/               small complete applications (contact_workflow, batch_audit,
                        airline, filesystem); each is runnable with `python -m`
benchmarks/             τ² airline and retail ports, runners, reports and studies
  tau2_airline/         airline catalog, policies, procedures, native bridge, runner
  tau2_retail/          retail catalog, policies, procedures
  results/              committed benchmark outputs and their READMEs
  runs/                 frozen live runs (ignored by Git; never edit)
tests/                  pytest suite, one module per feature (test_<area>_<topic>.py)
docs/dev-manual/        developer manual (tracked)
```

Other files under `docs/` and the top-level planning and review notes are local
working documents. They are ignored by Git and must not be linked from tracked files.

## Commands

Python 3.12 or newer.

```sh
python -m pip install -e '.[dev]'
python -m pytest                     # full suite; slow with Dafny (about 10 minutes)
python -m pytest tests/test_plans.py -q
ruff check .
ruff format --check .
```

- **Dafny 4.10** is needed for verification tests. Set `SOTERIA_DAFNY` to the
  executable. Tests that need it skip without it
  (`skipif(not os.environ.get("SOTERIA_DAFNY"))`); do not count a skipped Dafny
  test as passing.
- **τ² tests** `importorskip("tau2")` and skip without the original data.
- **A different `soteria` installed in the environment**: run modules outside pytest
  with `PYTHONPATH=src` (pytest already sets `pythonpath = ["src"]`).
- **Live model runs** cost money. Do not start one without being asked; replay
  saved runs first (see [benchmarks](docs/dev-manual/benchmarks.md)).

## Code style

Formatting and imports follow Ruff (`line-length = 100`, lint `E4,E7,E9,F,I`,
target `py312`). Beyond that:

- **Module docstrings.** Every module starts with a one-sentence docstring that
  says what it is for, e.g. `"""Tool declarations and contracts; executable
  functions are bound separately."""`.
- **Immutable data.** Declarations, IR nodes, events and results are
  `@dataclass(frozen=True, slots=True)`. Use tuples, not lists, and `FrozenMap` /
  `freeze` from `soteria.language.values` for values that cross an API boundary.
  Copy external input in and freeze it; hand executors a mutable copy.
- **Validate at construction.** `__post_init__` checks every field and raises
  `TypeError` or `ValueError` with a plain sentence. Use exact type checks
  (`type(x) is int`) where `bool` must not pass as `int`, and normalize in place
  with `object.__setattr__` (for example, sort and deduplicate resource groups).
- **Errors are explicit.** Each layer has its own `ValueError` subclass
  (`ConfigurationError`, `PlanSyntaxError`, `PlanValidationError`,
  `CompilationError`, `TranslationError`, `TrackingError`, `SessionError`,
  `EvidenceError`, ...). Never catch broadly to continue; resource limits raise
  instead of truncating.
- **Interfaces are `Protocol`s.** Applications implement `ToolCatalog`,
  `PlanLibrary`, `PolicySet`, `TaskType` and executors with ordinary objects. The
  library has no runtime dependencies: model SDKs, HTTP clients and agent
  frameworks stay in adapters, benchmarks or examples.
- **Small public surface.** Export public names from `soteria/__init__.py` (hosts)
  or `soteria/authoring.py` (authors) with an explicit `__all__`. Underscore-prefix
  everything else.
- **Names say what things are.** Prefer complete words (`observation`,
  `configuration`) to abbreviations. Comments explain why, not what.
- **Keep the paper's semantics.** The NeurIPS 2026 paper is the specification.
  Optimizations may change how something is computed, not what is accepted.

## Invariants every change must keep

- Nothing that was not checked is reported as satisfied. Unsupported, unknown,
  timed-out and skipped obligations stay visible as such in reports, completion
  results and guidance.
- A failed or timed-out proof is `unknown`, never a counterexample, and never
  admits a plan through the verified path.
- Runtime checks apply to every actual call, whether the plan was verified or
  admitted with `install_unverified_plan`.
- Proof artifacts bind their complete premises (configuration, plan, task, inputs,
  history, language and backend versions). A change to what a component means
  bumps its version so cached proofs, certificates and checkpoints are invalidated,
  not silently reused: `LANGUAGE_VERSION` (`language/encoding.py`),
  `COMPILER_VERSION` (`language/compilation.py`), `BACKEND_VERSION`
  (`verification/dafny/plans.py`), `SUMMARY_VERSION` (`verification/summaries.py`),
  and `CHECKPOINT_FORMAT` (`runtime/checkpoints.py`) for saved sessions.
- Runtime evaluation and the Dafny translation agree. When you change one, add a
  differential test against the other (see `tests/test_dafny_*` and the oracles in
  `tests/`).
- Never print, log, serialize or commit an API key. Keys live in
  `.soteria/settings.json` (ignored by Git; only the template is tracked).
  Inspect such a file by its mode and by `python -m soteria.settings <provider>`,
  which reports where a key comes from without showing it.

## Tests

- Plain pytest functions named as sentences describing the behavior
  (`test_the_key_is_taken_from_the_first_place_that_has_one`).
- New behavior needs a test with the change, including rejection cases: wrong
  types, stale evidence, limits exceeded, duplicate callbacks.
- Fixtures that are data go in `tests/fixtures/`. Applications used by several
  tests go in `examples/`.

## Commits

Conventional subject lines in the imperative: `type(scope): summary`, for example
`feat(language): count finite predicate matches with Dafny parity` or
`fix(dafny): expand nested finite evidence`. Types used: `feat`, `fix`, `perf`,
`test`, `docs`, `chore`. Scopes are package or area names: `language`,
`runtime`, `guidance`, `dafny`, `agent`, `api`, `tau2`, `benchmarks`, `examples`.
One logical change per commit, with its tests.
