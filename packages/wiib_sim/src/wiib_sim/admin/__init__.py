"""Admin subpackage and core router/service registry exports."""

from wiib_sim.admin.registry import CoreServices, build_core_services, get_core_routers
from wiib_sim.admin.routes import DailyInterestRateRequest, create_admin_routers

__all__ = [
    "CoreServices",
    "DailyInterestRateRequest",
    "build_core_services",
    "create_admin_routers",
    "get_core_routers",
]
