from anchor.plan import Plan
from anchor.verify.language.core import Spec
from anchor.verify.language.pgraph import provenance_graph_of
from loguru import logger

class Verifier:
    def __init__(self, plan: Plan):
        self.specs: list[Spec] = []
        self.plan = plan
        self.pgraph = provenance_graph_of(plan)

    def add(self, spec: Spec) -> 'Verifier':
        """Add a specification predicate to be verified."""
        self.specs.append(spec)
        return self

    def check_all(self) -> tuple[bool, list[tuple[Spec, bool, str]]]:
        """Verify all specs.  Returns (all_passed, [(spec, passed, msg), ...])."""
        results: list[tuple[Spec, bool, str]] = []
        all_ok = True
        for spec in self.specs:
            desc = spec.describe()
            logger.info(f"[Verify] Checking: {desc}")
            ok = spec.check(self.pgraph, {})
            msg = f"{'PASS' if ok else 'FAIL'}: {desc}"
            results.append((spec, ok, msg))
            if ok:
                logger.success(f"[Verify]   {msg}")
            else:
                logger.warning(f"[Verify]   {msg}")
                all_ok = False
        return all_ok, results