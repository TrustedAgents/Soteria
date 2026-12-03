"""Append lemmas of named predicates, proved once per verifier and then assumed.

A program that appends a sub-plan's segment names each ``any`` over a grown log as
a predicate and calls a lemma stating that it stays true when rows are appended
(``ExpressionEncoder``). The lemmas depend only on the policies, not on the plan,
and proving them again in every program costs more than the plan's own proof. So
they are proved in a program of their own, by the trusted verifier, and later
programs state them without a proof.

A lemma is identified by its predicate's key: the quantifier with its values left
open. Equal keys give the same definition and the same lemma up to the names of
generated symbols. The record is process-local, like every proof artifact here.
"""

from threading import Lock
from time import monotonic

from soteria.language.values import fingerprint
from soteria.verification.reports import Obligation, VerificationProgram


class LemmaLibrary:
    def __init__(self, runner, *, seconds: int | None = None):
        self.runner, self.seconds = runner, seconds
        self._proved: set = set()
        self._lock = Lock()
        # Time spent proving lemmas, and verifier runs made for them.
        self.elapsed_seconds = 0.0
        self.runs = 0

    def prepare(self, encoder, text: str) -> None:
        """Prove the lemmas ``text`` needs that are not yet proved, and tell the encoder.

        A lemma that fails to prove stays unproved: the program then carries its
        proof and fails with it. Nothing is assumed that was not proved.
        """
        with self._lock:
            encoder.proved_lemmas = frozenset(self._proved)
        library = encoder.lemma_library(text)
        if library is None:
            return
        source, symbols, keys = library
        program = VerificationProgram(
            source,
            (Obligation("lemmas", "append_lemmas", "library"),),
            (),
            {"lemma_library": fingerprint(source)},
            symbols=symbols,
        )
        limited = getattr(self.runner, "limited", None)
        runner = limited(self.seconds) if limited is not None and self.seconds else self.runner
        started = monotonic()
        report = runner.verify(program)
        with self._lock:
            self.elapsed_seconds += monotonic() - started
            self.runs += 1
            if report.program == program and report.proved:
                self._proved.update(keys)
            encoder.proved_lemmas = frozenset(self._proved)
