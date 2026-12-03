"""Public composition root for existing agents and local tool execution."""

from soteria.adapters.execution import ExecutionResult, MediatedExecutor
from soteria.interfaces.configuration import (
    ConfigurationError,
    ConfigurationSnapshot,
    load_configuration,
)
from soteria.interfaces.tools import ToolExecutor
from soteria.runtime.checkpoints import SessionCheckpoint
from soteria.runtime.events import CallRequest
from soteria.runtime.replay import replay_session
from soteria.runtime.session import Session
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.service import VerificationService


class Soteria:
    def __init__(
        self,
        *,
        tools=(),
        plans=(),
        policies=(),
        task_types=(),
        executor: ToolExecutor | None = None,
        dafny: DafnyRunner | None = None,
        frontier_limit: int = 1024,
        proof_cache_size: int = 128,
        expansion_limit: int = 4096,
        historical_checker=None,
        modular_verification: bool = True,
        trace_contracts: bool = True,
        reachability_scope: str | None = None,
    ):
        if type(frontier_limit) is not int or frontier_limit < 1:
            raise ValueError("Frontier limit must be a positive integer")
        self._snapshot = load_configuration(
            tools=tools, plans=plans, policies=policies, task_types=task_types
        )
        self._verification = VerificationService(
            self._snapshot,
            dafny,
            cache_size=proof_cache_size,
            expansion_limit=expansion_limit,
            modular=modular_verification,
            trace_contracts=trace_contracts,
            reachability_scope=reachability_scope,
        )
        self._executor = None if executor is None else MediatedExecutor(self._snapshot, executor)
        self._frontier_limit = frontier_limit
        self._historical_checker = historical_checker

    @property
    def snapshot(self) -> ConfigurationSnapshot:
        return self._snapshot

    def prepare(self, task_type: str, context: object = None) -> dict[str, bool]:
        """Certify the plan library for a task before its first use.

        Returns which plans were certified. Uncertified plans are still verified
        when used, by inlining their bodies.
        """
        return self._verification.certify_library(task_type, context)

    def start_session(self, task_type: str, context: object = None) -> Session:
        return Session(
            self._snapshot,
            task_type,
            context,
            frontier_limit=self._frontier_limit,
            verification=self._verification,
            historical_checker=self._historical_checker,
        )

    def execute(self, session: Session, request: CallRequest) -> ExecutionResult:
        if self._executor is None:
            raise ConfigurationError("No local executor is configured; use the external call hooks")
        return self._executor.execute(session, request)

    def restore_session(self, checkpoint: SessionCheckpoint, *, task_type: str) -> Session:
        return replay_session(
            self._snapshot,
            checkpoint,
            task_type=task_type,
            frontier_limit=self._frontier_limit,
            verification=self._verification,
            historical_checker=self._historical_checker,
        )
