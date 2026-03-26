from anchor.plan import Plan
from anchor.verify.language.core import Spec
from anchor.verify.language.pgraph import provenance_graph_of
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
    
    def check(self, spec: Spec) -> tuple[bool, str]:
        """Check a single spec.  Returns (passed, msg)."""
        desc = spec.describe()
        logger.info(f"[Verify] Checking: {desc}")
        err = spec.check(self.pgraph, {}, self.proof_cache)
        ok = err is None
        if ok:
            msg = f"PASS: {desc}"
            logger.success(f"[Verify]   {msg}")
        else:
            msg = f"FAIL: {desc} — {err}"
            logger.warning(f"[Verify]   {msg}")
        return ok, msg

    def check_all(self) -> tuple[bool, list[tuple[Spec, bool, str]]]:
        """Verify all specs.  Returns (all_passed, [(spec, passed, msg), ...])."""
        results: list[tuple[Spec, bool, str]] = []
        all_ok = True
        for spec in self.specs:
            desc = spec.describe()
            logger.info(f"[Verify] Checking: {desc}")
            err = spec.check(self.pgraph, {}, self.proof_cache)
            ok = err is None
            if ok:
                msg = f"PASS: {desc}"
                logger.success(f"[Verify]   {msg}")
            else:
                msg = f"FAIL: {desc} — {err}"
                logger.warning(f"[Verify]   {msg}")
                all_ok = False
            results.append((spec, ok, msg))
        return all_ok, results