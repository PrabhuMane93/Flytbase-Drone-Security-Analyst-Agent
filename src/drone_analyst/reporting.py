"""Facts for the agent, summaries and app. Code does all the counting."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

from .config import Site
from .models import AnalysisStatus, CoverageState
from .rules import describe, rule_name, sample_evenly
from .storage import Store

EVENT_GAP_SECONDS = 10
TIMELINE_PARTS = 12


def local_time(site: Site, text: str) -> str:
    when = datetime.fromisoformat(text).astimezone(ZoneInfo(site.timezone))
    return when.isoformat(timespec="seconds")


def coverage_periods(
    store: Store, site: Site, stream_id: str, zone: str | None = None
) -> list[dict]:
    """Join back-to-back frames with the same state. Long gaps between frames stay separate."""
    max_step = 5  # seconds
    periods: dict[str, list[dict]] = {}
    for row in store.coverage(stream_id, zone):
        when = datetime.fromisoformat(row["captured_at"])
        zone_periods = periods.setdefault(row["zone"], [])
        last = zone_periods[-1] if zone_periods else None
        if (
            last
            and last["state"] == row["state"]
            and (when - last["_end"]).total_seconds() <= max_step
        ):
            last["_end"] = when
            last["frames"] += 1
        else:
            zone_periods.append(
                {"zone": row["zone"], "state": row["state"], "_start": when, "_end": when,
                 "frames": 1}
            )  # fmt: skip
    result = []
    for zone_periods in periods.values():
        for period in zone_periods:
            start, end = period.pop("_start"), period.pop("_end")
            result.append(
                period
                | {
                    "start": local_time(site, start.isoformat()),
                    "end": local_time(site, end.isoformat()),
                }
            )
    return result


def patrol_facts(store: Store, site: Site, stream_id: str) -> dict:
    stream = next((s for s in store.streams() if s["stream_id"] == stream_id), None)
    if stream is None:
        raise ValueError(f"no frames for {stream_id}")
    by_zone: dict[str, Counter] = {zone: Counter() for zone in site.zones}
    for row in store.coverage(stream_id):
        by_zone[row["zone"]][row["state"]] += 1
    return {
        "stream_id": stream_id,
        "start": local_time(site, stream["start"]),
        "end": local_time(site, stream["end"]),
        "frames": stream["frames"],
        "coverage_limited": any(
            states[CoverageState.OBSERVED] < stream["frames"] for states in by_zone.values()
        ),
        "observed_frames_by_zone": {
            site.place_name(zone): f"{states[CoverageState.OBSERVED]} of {states.total()}"
            for zone, states in by_zone.items()
        },
        "alerts": [
            {
                "rule": alert["rule"],
                "status": alert["status"],
                "time": local_time(site, alert["raised_at"]),
                "message": alert["message"],
                "frame_ids": alert["frame_ids"],
            }
            for alert in store.alerts(stream_id)
        ],
    }


def event_log(store: Store, site: Site, stream_id: str) -> list[dict]:
    """Group repeated sightings into readable log entries.

    A new entry starts after more than 10 seconds without a sighting. This keeps the
    log short. Entries aren't visits, because the drone may have looked away.
    """
    entries: list[dict] = []
    latest: dict[tuple, dict] = {}
    for row in store.sightings(stream_id):
        when = datetime.fromisoformat(row["captured_at"])
        key = (row["kind"], row["color"], row["label"], row["zone"])
        entry = latest.get(key)
        if entry is None or (when - entry["_last"]).total_seconds() > EVENT_GAP_SECONDS:
            name = row["label"] or describe(f"{row['kind']}:{row['color']}")
            place = f"at {site.place_name(row['zone'])}" if row["zone"] else "in an unknown zone"
            start = when.astimezone(ZoneInfo(site.timezone))
            entry = {
                "event": f"{name[0].upper()}{name[1:]} spotted {place}, {start:%H:%M:%S}",
                "start": local_time(site, row["captured_at"]),
                "sightings": 0,
                "activities": Counter(),
                "first_frame": row["frame_id"],
            }
            entries.append(entry)
            latest[key] = entry
        entry["_last"] = when
        entry["end"] = local_time(site, row["captured_at"])
        entry["sightings"] += 1
        entry["activities"][row["activity"]] += 1
    for entry in entries:
        del entry["_last"]
        entry["activities"] = [name for name, _ in entry["activities"].most_common()]
    return entries


def object_inventory(store: Store, site: Site, stream_id: str) -> list[dict]:
    """Group every sighting by type and colour, with the most sightings first."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in store.sightings(stream_id):
        groups[f"{row['kind']}:{row['color']}"].append(row)
    result = []
    for subject, rows in sorted(groups.items(), key=lambda item: -len(item[1])):
        per_frame = Counter(row["frame_id"] for row in rows)
        result.append(
            {
                "object": describe(subject),
                "names": sorted({row["label"] for row in rows if row["label"]}),
                "sightings": len(rows),  # not a count of different people or objects
                "frames": len(per_frame),
                "most_in_one_frame": max(per_frame.values()),
                "first_seen": local_time(site, rows[0]["captured_at"]),
                "last_seen": local_time(site, rows[-1]["captured_at"]),
                "zones": sorted({row["zone"] or "unknown" for row in rows}),
                "frame_ids": sample_evenly(list(per_frame), 3),
            }
        )
    return result


def timeline(
    store: Store, site: Site, stream_id: str, parts: int = TIMELINE_PARTS
) -> list[dict]:
    """Split a patrol into equal parts, so even a long one fits in the model's context."""
    frames = store.all_frames(stream_id)
    if not frames:
        raise ValueError(f"no frames for {stream_id}")
    start = datetime.fromisoformat(frames[0]["captured_at"])
    end = datetime.fromisoformat(frames[-1]["captured_at"])
    parts = min(parts, len(frames))
    length = (end - start) / parts

    def part_of(text: str) -> int:
        if not length:
            return 0
        return min(int((datetime.fromisoformat(text) - start) / length), parts - 1)

    frames_by_part, rows_by_part = defaultdict(list), defaultdict(list)
    for frame in frames:
        frames_by_part[part_of(frame["captured_at"])].append(frame)
    for row in store.sightings(stream_id):
        rows_by_part[part_of(row["captured_at"])].append(row)
    observed: dict[int, Counter] = defaultdict(Counter)
    for row in store.coverage(stream_id):
        if row["state"] == CoverageState.OBSERVED:
            observed[part_of(row["captured_at"])][row["zone"]] += 1
    alerts_by_part = defaultdict(list)
    for alert in store.alerts(stream_id):
        alerts_by_part[part_of(alert["raised_at"])].append(
            f"{alert['status']} {rule_name(alert['rule'])}"
        )

    result = []
    for i in range(parts):
        inside, rows = frames_by_part[i], rows_by_part[i]
        objects = Counter(describe(f"{row['kind']}:{row['color']}") for row in rows)
        usable = [
            f for f in inside if f["analysis_status"] == AnalysisStatus.OK and f["description"]
        ]
        # Use each description once, then pick up to two from across this part.
        unique = list({f["description"]: f for f in reversed(usable)}.values())
        unique.sort(key=lambda f: (f["captured_at"], f["frame_id"]))
        result.append(
            {
                # Period times only show how the patrol was split. seen_from and seen_to
                # are the real first and last sightings in this period.
                "period_start": local_time(site, (start + length * i).isoformat()),
                "period_end": local_time(site, (start + length * (i + 1)).isoformat()),
                "seen_from": local_time(site, rows[0]["captured_at"]) if rows else None,
                "seen_to": local_time(site, rows[-1]["captured_at"]) if rows else None,
                "frames": len(inside),
                "failed_or_unusable": sum(
                    f["analysis_status"] != AnalysisStatus.OK for f in inside
                ),
                # A zone missing here was fully observed whenever there was a frame.
                "observed_frames_in_partly_seen_zones": {
                    site.place_name(zone): observed[i][zone]
                    for zone in site.zones
                    if observed[i][zone] < len(inside) or not inside
                },
                "sightings": dict(objects.most_common(5)),
                "other_object_types": max(0, len(objects) - 5),
                "activities": [a for a, _ in Counter(r["activity"] for r in rows).most_common(3)],
                "zones_with_sightings": sorted({r["zone"] or "unknown" for r in rows}),
                "alerts": dict(Counter(alerts_by_part[i])),
                "examples": [
                    {"frame_id": f["frame_id"], "description": f["description"][:160]}
                    for f in (unique if len(unique) <= 2 else [unique[0], unique[-1]])
                ],
            }
        )
    return result


def summary_facts(store: Store, site: Site, stream_id: str) -> dict:
    """Everything a summary may use. Its size stays limited for long patrols."""
    facts = patrol_facts(store, site, stream_id)
    objects = object_inventory(store, site, stream_id)
    events = event_log(store, site, stream_id)
    shown = [events[i] for i in sample_evenly(list(range(len(events))), 12)]
    return facts | {
        "events": [
            {key: entry[key] for key in ("event", "start", "end", "activities")}
            for entry in shown
        ],
        "events_not_shown": len(events) - len(shown),
        "objects": objects[:10],
        "other_object_types": max(0, len(objects) - 10),
        "timeline": timeline(store, site, stream_id),
    }


def template_summary(facts: dict) -> str:
    """One sentence that doesn't need a model."""
    seen = ", ".join(item["object"] for item in facts.get("objects", [])[:5])
    counts = Counter(f"{a['status']} {rule_name(a['rule'])}" for a in facts["alerts"])
    alerts = ", ".join(f"{n} {name}" for name, n in counts.items()) or "no alerts"
    coverage = "; ".join(
        f"{zone}: {frames}" for zone, frames in facts["observed_frames_by_zone"].items()
    )
    sightings = f"sightings of {seen}" if seen else "no recorded sightings"
    return (
        f"{facts['frames']} frames with {sightings} and {alerts}; "
        f"frames observed by zone: {coverage}."
    )
