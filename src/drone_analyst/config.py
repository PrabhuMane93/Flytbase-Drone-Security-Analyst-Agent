"""Load and check the site and rule settings."""

from __future__ import annotations

from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models import Kind

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Zone(Strict):
    name: str
    aliases: list[str] = Field(default_factory=list)
    polygon: list[tuple[int, int]] = Field(min_length=3)  # full video frame pixels


class Area(Strict):
    name: str
    zones: list[str] = Field(min_length=1)


class Viewpoint(Strict):
    x_m: float
    y_m: float
    altitude_m: float
    crop: tuple[int, int, int, int]  # x, y, width, height in the full video frame
    zones: list[str]


class RouteStop(Strict):
    viewpoint: str
    seconds: float = Field(gt=0)


class Site(Strict):
    name: str
    timezone: str
    position_tolerance_m: float = Field(gt=0)
    altitude_tolerance_m: float = Field(gt=0)
    max_telemetry_age_seconds: float = Field(ge=0)
    zones: dict[str, Zone]
    areas: dict[str, Area] = Field(default_factory=dict)
    viewpoints: dict[str, Viewpoint]
    patrol_route: list[RouteStop]

    @model_validator(mode="after")
    def check_references(self) -> Site:
        for name, view in self.viewpoints.items():
            missing = set(view.zones) - set(self.zones)
            if missing:
                raise ValueError(f"viewpoint {name} uses unknown zones: {sorted(missing)}")
            left, top, width, height = view.crop
            for zone in view.zones:
                if not all(
                    left <= x <= left + width and top <= y <= top + height
                    for x, y in self.zones[zone].polygon
                ):
                    raise ValueError(f"{zone} doesn't fit fully inside the {name} view")
        for name, area in self.areas.items():
            if name in self.zones:
                raise ValueError(f"{name} is used for both a zone and an area")
            missing = set(area.zones) - set(self.zones)
            if missing:
                raise ValueError(f"area {name} uses unknown zones: {sorted(missing)}")
        for stop in self.patrol_route:
            if stop.viewpoint not in self.viewpoints:
                raise ValueError(f"route uses unknown viewpoint: {stop.viewpoint}")
        return self

    def place_name(self, place: str) -> str:
        if place in self.zones:
            return self.zones[place].name
        return self.areas[place].name if place in self.areas else "unknown zone"

    def zone_at(self, x: float, y: float, margin: float = 30) -> str | None:
        """Return the zone at this ground point, or the nearest one within the margin."""
        distances = []
        for zone_id, zone in self.zones.items():
            edge = np.array(zone.polygon, dtype=np.float32)
            distances.append((cv2.pointPolygonTest(edge, (float(x), float(y)), True), zone_id))
        distance, zone_id = max(distances)  # positive means inside
        return zone_id if distance >= -margin else None

    def place_id(self, text: str) -> str | None:
        """Accept a zone or area by its ID or name."""
        wanted = text.strip().lower()
        for area_id, area in self.areas.items():
            if wanted in (area_id.lower(), area.name.lower()):
                return area_id
        return self.zone_id(text)

    def zone_id(self, text: str) -> str | None:
        wanted = text.strip().lower()
        for zone_id, zone in self.zones.items():
            names = [zone_id, zone.name, *zone.aliases]
            if wanted in {name.lower() for name in names}:
                return zone_id
        return None


class AfterHours(Strict):
    start: time
    end: time
    threshold_seconds: float = Field(gt=0)


class LoiteringRule(Strict):
    threshold_seconds: float = Field(gt=0)
    after_hours: AfterHours
    max_sighting_gap_seconds: float = Field(gt=0)

    def threshold_at(self, when: datetime, timezone: str) -> float:
        """Use the limit in force at the latest sighting."""
        local = when.astimezone(ZoneInfo(timezone)).time()
        start, end = self.after_hours.start, self.after_hours.end
        if start <= end:
            at_night = start <= local < end
        else:  # the window crosses midnight
            at_night = local >= start or local < end
        return self.after_hours.threshold_seconds if at_night else self.threshold_seconds


class AbsenceRule(Strict):
    min_frames: int = Field(ge=1)
    min_seconds: float = Field(ge=0)


class FrequencyRule(Strict):
    name: str
    kinds: list[Kind]
    area: str | None = None  # None means each zone is counted separately
    window_hours: float = Field(gt=0)
    alert_at_visits: int = Field(ge=2)


class EmergencyRule(Strict):
    repeat_after_seconds: float = Field(gt=0)


class Rules(Strict):
    loitering: LoiteringRule
    absence: AbsenceRule
    frequency: list[FrequencyRule]
    emergency: EmergencyRule


def load_site(path: Path = CONFIG_DIR / "site.yaml") -> Site:
    return Site.model_validate(yaml.safe_load(path.read_text()))


def load_rules(site: Site, path: Path = CONFIG_DIR / "rules.yaml") -> Rules:
    rules = Rules.model_validate(yaml.safe_load(path.read_text()))
    for rule in rules.frequency:
        if rule.area is not None and rule.area not in site.areas:
            raise ValueError(f"rule {rule.name} uses unknown area: {rule.area}")
    return rules
