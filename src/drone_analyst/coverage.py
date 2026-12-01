"""Work out which zones each frame could actually check."""

from __future__ import annotations

from math import hypot

from .config import Site
from .models import AnalysisStatus, CoverageState, FrameInput


def match_viewpoint(site: Site, frame: FrameInput) -> str | None:
    """Return the matching preset viewpoint, or None if we can't be sure."""
    telemetry = frame.telemetry
    if telemetry is None:
        return None
    age = abs((frame.captured_at - telemetry.captured_at).total_seconds())
    if age > site.max_telemetry_age_seconds:
        return None

    position = (telemetry.x_m, telemetry.y_m, telemetry.altitude_m)
    if all(value is not None for value in position):
        matches = []
        for name, view in site.viewpoints.items():
            distance = hypot(telemetry.x_m - view.x_m, telemetry.y_m - view.y_m)
            height = abs(telemetry.altitude_m - view.altitude_m)
            if distance <= site.position_tolerance_m and height <= site.altitude_tolerance_m:
                matches.append((distance, name))
        match = min(matches)[1] if matches else None
        # If the position and named location disagree, trust neither.
        if telemetry.location and telemetry.location != match:
            return None
        return match

    if any(value is not None for value in position):
        return None  # incomplete position
    return telemetry.location if telemetry.location in site.viewpoints else None


def coverage_for(
    site: Site, viewpoint: str | None, status: AnalysisStatus
) -> dict[str, CoverageState]:
    if viewpoint is None:
        return {zone: CoverageState.UNKNOWN for zone in site.zones}
    in_view = (
        CoverageState.OBSERVED if status == AnalysisStatus.OK else CoverageState.UNUSABLE
    )
    visible = site.viewpoints[viewpoint].zones
    return {
        zone: in_view if zone in visible else CoverageState.NOT_IN_VIEW for zone in site.zones
    }
