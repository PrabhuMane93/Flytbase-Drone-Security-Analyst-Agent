"""Event log, object list and timeline."""

import pytest

from drone_analyst.config import ROOT
from drone_analyst.pipeline import Pipeline
from drone_analyst.reporting import event_log, object_inventory, summary_facts, timeline
from drone_analyst.scenario import load_scenario, scenario_frames

TRUCK = "Blue Ford F150 parked at west car park"


def events(store, site):
    return [entry["event"] for entry in event_log(store, site, "test")]


def test_truck_is_logged_like_the_sample_output(run, store, site):
    run.send_range(0, 5, TRUCK)
    [entry] = event_log(store, site, "test")
    assert entry["event"] == "Blue Ford F150 spotted at Car park (west), 14:00:00"
    assert (entry["sightings"], entry["first_frame"]) == (6, "f0")
    # The model name is only wording. Matching still uses type and colour.
    assert {v["subject"] for v in store.visits("test")} == {"truck:blue"}


def test_new_entry_needs_more_than_ten_seconds_without_a_sighting(run, store, site):
    for second in (0, 10, 21):
        run.send(second, TRUCK)
    assert [e["sightings"] for e in event_log(store, site, "test")] == [2, 1]


def test_people_and_unknown_zones_are_readable(run, store, site):
    run.send(0, "Two people in orange top walking near bollards")
    run.send(1, "Grey car")
    assert events(store, site) == [
        "Person in an orange top spotted at Bollard plaza, 14:00:00",
        "Grey car spotted in an unknown zone, 14:00:01",
    ]


def test_object_list_uses_every_sighting(run, store, site):
    run.send_range(0, 30, "Two people in red top standing near bollards")
    run.send(31, TRUCK)
    people, truck = object_inventory(store, site, "test")
    assert (people["sightings"], people["frames"], people["most_in_one_frame"]) == (62, 31, 2)
    assert truck["names"] == ["Blue Ford F150"]


def test_timeline_covers_everything_in_at_most_twelve_parts(run, store, site):
    run.send_range(0, 59, TRUCK)
    run.send_range(60, 120, "No activity", "plaza")
    parts = timeline(store, site, "test")
    assert len(parts) == 12
    assert sum(part["frames"] for part in parts) == 121
    assert sum(part["sightings"].get("blue truck", 0) for part in parts) == 60
    assert parts[0]["observed_frames_in_partly_seen_zones"] == {}
    assert parts[-1]["observed_frames_in_partly_seen_zones"]["Car park (west)"] == 0
    assert all(len(part["examples"]) <= 2 for part in parts)


def test_timeline_shows_parts_with_no_frames(run, store, site):
    for second in (0, 1, 100):
        run.send(second, TRUCK)
    middle = timeline(store, site, "test")[1]
    assert middle["frames"] == 0
    assert len(middle["observed_frames_in_partly_seen_zones"]) == len(site.zones)


def test_timeline_works_with_one_frame_and_failures(run, store, site):
    run.send(0, "??? signal lost")
    [part] = timeline(store, site, "test")
    assert (part["failed_or_unusable"], part["examples"]) == (1, [])
    assert events(store, site) == []


@pytest.mark.parametrize(
    "path", sorted((ROOT / "scenarios").glob("*.yaml")), ids=lambda path: path.stem
)
def test_every_alert_appears_once_in_the_timeline(path, site, rules, store):
    scenario = load_scenario(path)
    pipeline = Pipeline(site, rules, store, scenario.id)
    for frame, analysis in scenario_frames(scenario, site):
        pipeline.process(frame, analysis)
    facts = summary_facts(store, site, scenario.id)
    shown = sum(sum(part["alerts"].values()) for part in facts["timeline"])
    assert shown == len(facts["alerts"])


def test_summary_gets_real_sighting_times_not_period_times(site, rules, store):
    scenario = load_scenario(ROOT / "scenarios" / "repeat_visits_confirmed.yaml")
    pipeline = Pipeline(site, rules, store, scenario.id)
    for frame, analysis in scenario_frames(scenario, site):
        pipeline.process(frame, analysis)
    facts = summary_facts(store, site, scenario.id)
    times = [(event["start"][11:19], event["end"][11:19]) for event in facts["events"]]
    assert times == [
        ("10:00:00", "10:00:10"), ("10:00:31", "10:00:40"), ("10:01:01", "10:01:10"),
    ]  # fmt: skip
    part = next(p for p in facts["timeline"] if p["period_start"][11:19] == "10:00:29")
    assert part["seen_from"][11:19] == "10:00:31"
    assert "start" not in part


def test_summary_events_are_limited(run, store, site):
    for second in range(0, 600, 20):
        run.send(second, TRUCK)
    facts = summary_facts(store, site, "test")
    assert (len(facts["events"]), facts["events_not_shown"]) == (12, 18)
