"""Simulated drone telemetry. None of it comes from a real drone."""

from __future__ import annotations

from datetime import datetime

from .config import Site
from .models import Telemetry


def telemetry_at(site: Site, viewpoint: str, captured_at: datetime) -> Telemetry:
    view = site.viewpoints[viewpoint]
    return Telemetry(
        captured_at=captured_at,
        x_m=view.x_m,
        y_m=view.y_m,
        altitude_m=view.altitude_m,
        location=viewpoint,
    )


def patrol_viewpoint(site: Site, elapsed_seconds: float) -> str:
    """Return the planned viewpoint. The route repeats and moves between stops instantly."""
    remaining = elapsed_seconds % sum(stop.seconds for stop in site.patrol_route)
    for stop in site.patrol_route:
        if remaining < stop.seconds:
            return stop.viewpoint
        remaining -= stop.seconds
    return site.patrol_route[-1].viewpoint
