"""Link sightings into visits without treating "not seen" as "not there"."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from .config import Rules, Site
from .models import Color, CoverageState, Detection, ProcessedFrame


@dataclass
class Visit:
    id: str
    stream_id: str
    subject: str
    kind: str
    zone: str  # a zone or a combined area
    first_seen: datetime
    last_seen: datetime
    start_evidence: str  # "first_sighting" or "after_confirmed_absence"
    # Each segment is (start time, frame ID). Later segments are possible extra
    # visits: the subject reappeared after a gap, so we can't tell if it left.
    segments: list[tuple[datetime, str]]
    frame_ids: list[str]
    observed_seconds: float = 0.0
    uncertain: bool = False
    closed: bool = False
    gap_since_seen: bool = field(default=False, repr=False)
    absent_frames: int = field(default=0, repr=False)
    absent_since: datetime | None = field(default=None, repr=False)

    @property
    def span_seconds(self) -> float:
        return (self.last_seen - self.first_seen).total_seconds()


class Tracker:
    """Tracks one stream. Never share a tracker between separate videos.

    With coverage_aware=False, every frame counts as a full check of every zone.
    That is the baseline for the coverage on/off comparison.
    """

    def __init__(self, site: Site, rules: Rules, coverage_aware: bool = True):
        self.areas = {name: area.zones for name, area in site.areas.items()}
        self.max_gap = rules.loitering.max_sighting_gap_seconds
        self.absence = rules.absence
        self.coverage_aware = coverage_aware
        self.open: dict[tuple[str, str], Visit] = {}
        self.history: dict[tuple[str, str], list[Visit]] = defaultdict(list)
        self.last_time: datetime | None = None

    def update(self, item: ProcessedFrame) -> list[Visit]:
        """Apply one frame in time order. Return the visits that changed."""
        now = item.frame.captured_at
        if self.last_time is not None and now < self.last_time:
            raise ValueError("frames must be processed in time order")
        step = (now - self.last_time).total_seconds() if self.last_time else 0.0
        self.last_time = now

        seen: dict[tuple[str, str], list[Detection]] = defaultdict(list)
        unplaced: set[str] = set()
        for detection in item.analysis.detections:
            if detection.zone and self._observed(item, detection.zone):
                seen[(detection.subject, detection.zone)].append(detection)
                for area, zones in self.areas.items():
                    if detection.zone in zones:
                        seen[(detection.subject, area)].append(detection)
            else:
                unplaced.add(detection.subject)

        changed: list[Visit] = []
        for key, visit in list(self.open.items()):
            if self.coverage_aware and (
                step > self.max_gap or not self._observed(item, visit.zone)
            ):
                visit.gap_since_seen = True
            if key not in seen and self._record_miss(item, visit, unplaced):
                del self.open[key]
                changed.append(visit)

        for key, detections in seen.items():
            changed.append(self._record_sighting(item, key, detections))
        return changed

    def _observed(self, item: ProcessedFrame, place: str) -> bool:
        """An area only counts as observed when all its zones are."""
        if not self.coverage_aware:
            return True
        zones = self.areas.get(place, [place])
        return all(item.coverage.get(zone) == CoverageState.OBSERVED for zone in zones)

    def _record_miss(self, item: ProcessedFrame, visit: Visit, unplaced: set[str]) -> bool:
        """Return True once the subject is confirmed absent."""
        # If a match is in the frame but we can't tell which zone it's in,
        # this frame can't show that it left.
        if not self._observed(item, visit.zone) or visit.subject in unplaced:
            visit.absent_frames = 0
            visit.absent_since = None
            visit.gap_since_seen = True
            return False

        now = item.frame.captured_at
        visit.absent_since = visit.absent_since or now
        visit.absent_frames += 1
        long_enough = (now - visit.absent_since).total_seconds() >= self.absence.min_seconds
        visit.closed = visit.absent_frames >= self.absence.min_frames and long_enough
        return visit.closed

    def _record_sighting(
        self, item: ProcessedFrame, key: tuple[str, str], detections: list[Detection]
    ) -> Visit:
        subject, zone = key
        now, frame_id = item.frame.captured_at, item.frame.id
        visit = self.open.get(key)

        if visit is None:
            earlier = self.history[key]
            visit = Visit(
                id=f"{item.frame.stream_id}|{zone}|{subject}|{len(earlier) + 1}",
                stream_id=item.frame.stream_id,
                subject=subject,
                kind=detections[0].kind,
                zone=zone,
                first_seen=now,
                last_seen=now,
                start_evidence="after_confirmed_absence" if earlier else "first_sighting",
                segments=[(now, frame_id)],
                frame_ids=[frame_id],
            )
            self.open[key] = visit
            earlier.append(visit)
        else:
            since_seen = (now - visit.last_seen).total_seconds()
            if not self.coverage_aware:
                visit.observed_seconds += since_seen
            elif since_seen <= self.max_gap and not visit.gap_since_seen:
                visit.observed_seconds += since_seen
            elif since_seen > self.max_gap and visit.gap_since_seen:
                visit.segments.append((now, frame_id))
            visit.last_seen = now
            visit.frame_ids.append(frame_id)

        visit.gap_since_seen = False
        visit.absent_frames = 0
        visit.absent_since = None
        # We can't separate two matching subjects, or match without a colour.
        if len(detections) > 1 or detections[0].color == Color.UNKNOWN:
            visit.uncertain = True
        return visit
