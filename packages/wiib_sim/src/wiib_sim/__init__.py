"""wiib_sim: Simulated trading engine, WebSocket gateway, and scheduled tasks."""

from __future__ import annotations

from typing import Any

from wiib_sim.tasks import SIM_SCHEDULED_JOB_IDS, SimScheduler

__all__ = [
    "SIM_SCHEDULED_JOB_IDS",
    "SimRuntime",
    "SimScheduler",
    "app",
    "create_app",
]


def __getattr__(name: str) -> Any:
    if name in ("SimRuntime", "app", "create_app"):
        from wiib_sim import app as app_module

        return getattr(app_module, name)
    raise AttributeError(f"module 'wiib_sim' has no attribute {name!r}")
