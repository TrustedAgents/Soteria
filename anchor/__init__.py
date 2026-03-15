from .system import (
    Pending,
    PlanID,
    Rule,
    TraceEvent,
    Halt,
    SystemConfig,
    PGAS,
)
from loguru import logger
import sys

logger.remove(0)
logger.add(sys.stderr, format="<level>{level: <8}</level> | <level>{message}</level>", colorize=True)

RESULT_VAR_NAME = "$__result__"
ANCHOR_DT_TAG = "__anchor_tagged__"