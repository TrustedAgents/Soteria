from soteria.plan import Plan
from soteria.verify.language.core import Spec
from soteria.verify.language.pgraph import provenance_graph_of
from loguru import logger
from collections import defaultdict

class Verifier:
    def __init__(self, plan: Plan):
        self.specs: list[Spec] = []
        self.plan = plan
        self.pgraph = provenance_graph_of(plan)
        self.proof_cache = defaultdict(defaultdict)

    def add(self, spec: Spec) -> 'Verifier':
        """Add a specification predicate to be verified."""
        self.specs.append(spec)
        return self
    
    def check(self, spec: Spec) -> tuple[bool, str, str | None]:
        """Check a single spec.  Returns (passed, msg, fix_prompt).

        *fix_prompt* is ``None`` when the spec passes, otherwise a
        human-readable instruction describing how to fix the plan.
        """
        desc = spec.describe()
        logger.info(f"[Verify] Checking: {desc}")
        err = spec.check(self.pgraph, {}, self.proof_cache)
        ok = err is None
        if ok:
            msg = f"PASS: {desc}"
            logger.success(f"[Verify]   {msg}")
            return ok, msg, None
        else:
            msg = f"FAIL: {desc} — {err}"
            # logger.warning(f"[Verify]   {msg}")
            return ok, msg, spec.fix()
    
    def finish(self) -> None:
        self.pgraph.finish()

    def check_all(self) -> tuple[bool, list[tuple[Spec, bool, str, str | None]]]:
        """Verify all specs.  Returns (all_passed, [(spec, passed, msg, fix_prompt), ...])."""
        results: list[tuple[Spec, bool, str, str | None]] = []
        all_ok = True
        for spec in self.specs:
            ok, msg, fix_prompt = self.check(spec)
            if not ok:
                all_ok = False
            results.append((spec, ok, msg, fix_prompt))
        return all_ok, results