"""Read scripted text frames. These test the logic, not the vision model.

Format: one or more sightings separated by ";", such as
"Blue truck parked at car park (west); two people standing near bollards".
"No activity" means the frame was checked and empty. Text we can't read is a
failed analysis. It never means "all clear".
"""

from __future__ import annotations

import re

from .config import Site
from .models import Activity, Analysis, AnalysisStatus, Color, Detection, Kind

KINDS = {
    "person": Kind.PERSON, "people": Kind.PERSON, "man": Kind.PERSON, "woman": Kind.PERSON,
    "car": Kind.CAR, "cars": Kind.CAR, "truck": Kind.TRUCK, "trucks": Kind.TRUCK,
    "ford f150": Kind.TRUCK, "van": Kind.VAN, "vans": Kind.VAN,
    "bicycle": Kind.BICYCLE, "hand truck": Kind.HAND_TRUCK, "box": Kind.BOX,
}  # fmt: skip
COLORS = {c.value: c for c in Color if c != Color.UNKNOWN} | {
    "gray": Color.GREY, "silver": Color.GREY, "striped": Color.MULTI,
}  # fmt: skip
ACTIVITIES = {a.value: a for a in Activity if a not in (Activity.PERSON_DOWN, Activity.UNKNOWN)}
ACTIVITIES |= {"lying on the ground": Activity.PERSON_DOWN, "entering": Activity.DRIVING}
COUNTS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4}


def _any(words) -> str:
    return "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))


SIGHTING = re.compile(
    rf"(?:(?P<count>{_any(COUNTS)})\s+)?(?:(?P<color>{_any(COLORS)})\s+)?(?P<kind>{_any(KINDS)})"
    rf"(?:\s+in\s+(?:an?\s+)?(?P<top>{_any(COLORS)})\s+(?:top|shirt|jacket))?"
    rf"(?:\s+(?P<activity>{_any(ACTIVITIES)}))?"
    rf"(?:\s+(?:at|in|near|on|by|beside)\s+(?:the\s+)?(?P<zone>.+))?",
    re.IGNORECASE,
)


def parse_text_frame(text: str, site: Site) -> Analysis:
    text = text.strip()
    cleaned = text.rstrip(".").strip()
    if cleaned.lower() == "no activity":
        return Analysis(status=AnalysisStatus.OK, description=text)
    if cleaned.lower() == "image unusable":
        return Analysis(status=AnalysisStatus.UNUSABLE, description=text)

    detections: list[Detection] = []
    for part in cleaned.split(";"):
        match = SIGHTING.fullmatch(part.strip())
        zone = site.zone_id(match["zone"]) if match and match["zone"] else None
        if match is None or (match["zone"] and zone is None):
            return Analysis(
                status=AnalysisStatus.FAILED,
                description=text,
                error=f"could not read: {part.strip()!r}",
            )
        color = match["top"] or match["color"]
        count = COUNTS[match["count"].lower()] if match["count"] else 1
        kind = KINDS[match["kind"].lower()]
        # Keep wording such as "Blue Ford F150" for the log. Matching still uses type and colour.
        name = " ".join(word for word in (match["color"], match["kind"]) if word)
        detection = Detection(
            kind=kind,
            color=COLORS[color.lower()] if color else Color.UNKNOWN,
            activity=ACTIVITIES[match["activity"].lower()]
            if match["activity"]
            else Activity.UNKNOWN,
            zone=zone,
            label=name if count == 1 and kind != Kind.PERSON else "",
        )
        detections += [detection.model_copy() for _ in range(count)]
    return Analysis(status=AnalysisStatus.OK, description=text, detections=detections)
