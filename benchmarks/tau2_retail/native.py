"""Native retail data and tools with the shared call and database recorder."""

from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.tools import RetailTools
from tau2.environment.environment import Environment

from benchmarks.tau2_airline.native import RecordedEnvironment

from .catalog import WRITES


def environment(data_dir, *, save=None, domain_name="retail", solo_mode=False):
    if solo_mode:
        raise ValueError("Retail has no solo mode")
    options = dict(
        domain_name=domain_name,
        policy=(data_dir / "policy.md").read_text(),
        tools=RetailTools(RetailDB.load(data_dir / "db.json")),
    )
    if save is None:
        return Environment(**options)
    return RecordedEnvironment(save=save, writes=WRITES, **options)
