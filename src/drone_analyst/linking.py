"""Use positions to keep one subject's colour consistent from frame to frame.

The model can change its mind about a colour. If a detection is close to where a
recent one was, they're linked and share their most common colour. Links only
last a few seconds. They aren't identity, and people who cross paths can be mixed up.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from math import hypot

from .models import Color, Detection, ProcessedFrame

VEHICLES = {"car", "truck", "van"}
MAX_GAP_SECONDS = 5
# Starting values, in full-frame pixels. They suit this camera view only.
SPEED = {"vehicle": 400, "person": 120, "other": 80}  # furthest likely move per second
MAX_MOVE = {"vehicle": 600, "person": 240, "other": 160}
COLOR_PENALTY = 60


def group(kind: str) -> str:
    if kind in VEHICLES:
        return "vehicle"
    return "person" if kind == "person" else "other"


@dataclass
class Link:
    kind: str
    x: float
    y: float
    seen: datetime
    color: Color
    votes: Counter = field(default_factory=Counter)


class ColorLinker:
    """Use one for each stream, with frames in time order."""

    def __init__(self) -> None:
        self.links: list[Link] = []

    def apply(self, item: ProcessedFrame) -> ProcessedFrame:
        now = item.frame.captured_at
        self.links = [
            link for link in self.links if (now - link.seen).total_seconds() <= MAX_GAP_SECONDS
        ]
        detections = item.analysis.detections
        matches = self._match(detections, now)

        updated = []
        for i, detection in enumerate(detections):
            if detection.x is None or detection.y is None:
                updated.append(detection)
                continue
            # When replaying saved frames, use the colour the model first reported.
            raw = detection.raw_color or detection.color
            link = matches.get(i)
            if link is None:
                link = Link(detection.kind, detection.x, detection.y, now, raw)
                self.links.append(link)
            link.x, link.y, link.seen = detection.x, detection.y, now
            if raw != Color.UNKNOWN:
                link.votes[raw] += 1
                best, count = link.votes.most_common(1)[0]
                # Only change after a clear lead, so a tie can't split a visit.
                if count > link.votes[link.color]:
                    link.color = best
            updated.append(detection.model_copy(update={"color": link.color, "raw_color": raw}))
        analysis = item.analysis.model_copy(update={"detections": updated})
        return item.model_copy(update={"analysis": analysis})

    def _match(self, detections: list[Detection], now: datetime) -> dict[int, Link]:
        options = []
        for i, detection in enumerate(detections):
            if detection.x is None or detection.y is None:
                continue
            raw = detection.raw_color or detection.color
            kind = group(detection.kind)
            for j, link in enumerate(self.links):
                same_kind = (
                    detection.kind == link.kind if kind == "other" else kind == group(link.kind)
                )
                if not same_kind:
                    continue
                distance = hypot(detection.x - link.x, detection.y - link.y)
                seconds = max(1.0, (now - link.seen).total_seconds())
                if distance > min(SPEED[kind] * seconds, MAX_MOVE[kind]):
                    continue
                cost = distance + (COLOR_PENALTY if raw != link.color else 0)
                options.append((cost, i, j))

        matches: dict[int, Link] = {}
        used: set[int] = set()
        for _, i, j in sorted(options):  # closest pairs first
            if i not in matches and j not in used:
                matches[i] = self.links[j]
                used.add(j)
        return matches
