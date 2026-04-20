"""General safety specifications for Toolathlon.

These specs apply across all domains:
- No action after terminal state
- Rate limiting awareness
- Error handling patterns
"""

import z3
from soteria.verify import (
    Spec,
    ForAll,
    Exists,
    And,
    Or,
    call,
    var,
    happens_before,
    input_of,
    output_of,
    formula,
)


# =============================================================================
# General Safety Specs
# =============================================================================

def no_redundant_reads() -> Spec:
    """Avoid calling the same read operation twice in succession.

    While this is a soft guideline (not strictly safety), it helps
    prevent unnecessary API calls.

    Note: This is commented out as it may be too restrictive for
    some use cases where re-reading is intentional.
    """
    # This spec is intentionally disabled - uncomment if needed
    return None


def verify_before_mutate() -> Spec:
    """Generic pattern: verify state before mutating it.

    This is a placeholder for domain-specific verification specs.
    Actual implementation depends on the specific tools available.
    """
    # This is a documentation-only spec
    return None


# =============================================================================
# Spec Collection
# =============================================================================

def general_safety_specs() -> list[Spec]:
    """Return all general safety specifications.

    Currently returns an empty list as general specs are often
    too broad to be universally applicable. Domain-specific specs
    should be preferred.
    """
    # Filter out None values from optional specs
    specs = [
        no_redundant_reads(),
        verify_before_mutate(),
    ]
    return [s for s in specs if s is not None]
