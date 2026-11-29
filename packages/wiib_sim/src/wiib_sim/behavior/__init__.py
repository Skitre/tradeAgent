"""wiib_sim.behavior: Internal user behavior analytics API for wiib-agent."""

from wiib_sim.behavior.routes import create_behavior_router
from wiib_sim.behavior.service import (
    BehaviorDataService,
    classify_leverage_usage,
    futures_category,
)

__all__ = [
    "BehaviorDataService",
    "classify_leverage_usage",
    "create_behavior_router",
    "futures_category",
]
