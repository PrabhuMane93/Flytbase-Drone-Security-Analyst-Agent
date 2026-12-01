"""Load scripted text-frame scenarios from YAML."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from pydantic import AwareDatetime, Field

from .config import Site, Strict
from .models import Analysis, FrameInput
from .telemetry import telemetry_at
from .text_parser import parse_text_frame


class Segment(Strict):
    start: float = Field(ge=0)  # seconds from the start of the scenario
    end: float | None = None  # included; leave out for a single frame
    every: float = Field(default=1, gt=0)
    viewpoint: str | None  # null means telemetry is missing
    text: str


class Scenario(Strict):
    id: str
    description: str
    start_time: AwareDatetime
    segments: list[Segment]
    expected: dict[str, str] = Field(default_factory=dict)  # rule -> status


def load_scenario(path: Path) -> Scenario:
    return Scenario.model_validate(yaml.safe_load(path.read_text()))


def scenario_frames(scenario: Scenario, site: Site) -> Iterator[tuple[FrameInput, Analysis]]:
    number = 0
    for segment in scenario.segments:
        offset = segment.start
        end = segment.start if segment.end is None else segment.end
        while offset <= end:
            number += 1
            when: datetime = scenario.start_time + timedelta(seconds=offset)
            telemetry = telemetry_at(site, segment.viewpoint, when) if segment.viewpoint else None
            frame = FrameInput(
                id=f"{scenario.id}-{number:05d}",
                stream_id=scenario.id,
                captured_at=when,
                source="text",
                telemetry=telemetry,
            )
            yield frame, parse_text_frame(segment.text, site)
            offset += segment.every
