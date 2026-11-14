"""Bounded shared compilation cache pinned to exact immutable definitions."""

from collections import OrderedDict
from concurrent.futures import Future
from threading import RLock

from soteria.language.compilation import COMPILER_VERSION, compile_plan
from soteria.language.encoding import LANGUAGE_VERSION
from soteria.language.plan_encoding import plan_data
from soteria.language.values import fingerprint, freeze


class CompilationCache:
    def __init__(self, snapshot, *, size=128, state_limit=10000):
        if type(size) is not int or size < 0:
            raise ValueError("Compilation cache size must be nonnegative")
        if type(state_limit) is not int or state_limit < 1:
            raise ValueError("Compilation state limit must be positive")
        self.snapshot, self.size, self.state_limit = snapshot, size, state_limit
        self._entries = OrderedDict()
        self._inflight = {}
        self._lock = RLock()

    def compile(self, plan):
        key = fingerprint(
            freeze(
                {
                    "configuration": self.snapshot.fingerprint,
                    "plan": plan_data(plan),
                    "language": LANGUAGE_VERSION,
                    "compiler": COMPILER_VERSION,
                    "state_limit": self.state_limit,
                }
            )
        )
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key]
            future = self._inflight.get(key)
            owner = future is None
            if owner:
                future = self._inflight[key] = Future()
        if not owner:
            return future.result()
        try:
            compiled = compile_plan(
                plan,
                {tool.id: tool for tool in self.snapshot.tools},
                {item.id: item for item in self.snapshot.plans},
                state_limit=self.state_limit,
            )
            with self._lock:
                if self.size:
                    self._entries[key] = compiled
                    while len(self._entries) > self.size:
                        self._entries.popitem(last=False)
            future.set_result(compiled)
            return compiled
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._lock:
                del self._inflight[key]
