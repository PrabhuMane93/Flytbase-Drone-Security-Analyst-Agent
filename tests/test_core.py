from datetime import timedelta

import pytest
from conftest import START

from drone_analyst.coverage import match_viewpoint
from drone_analyst.models import Activity, Color, FrameInput, Kind, Telemetry
from drone_analyst.rules import describe
from drone_analyst.telemetry import patrol_viewpoint, telemetry_at
from drone_analyst.text_parser import parse_text_frame

RED = "Person in red top standing near bollards"
CAR = "Grey car parked at car park (west)"


# Coverage


def states(run, frame_id):
    return {c["zone"]: c["state"] for c in run.store.coverage("test") if c["frame_id"] == frame_id}


def test_all_four_coverage_states(run):
    run.send(0, "No activity", "plaza")
    run.send(1, "Image unusable", "plaza")
    run.send(2, "No activity", None)
    assert states(run, "f0")["bollard_plaza"] == "observed"
    assert states(run, "f0")["car_park_east"] == "not_in_view"
    assert states(run, "f1")["bollard_plaza"] == "unusable"
    assert set(states(run, "f2").values()) == {"unknown"}


def test_unreadable_text_is_never_all_clear(run):
    run.send(0, "??? signal lost", "plaza")
    assert states(run, "f0")["bollard_plaza"] == "unusable"


@pytest.mark.parametrize(
    "change",
    [
        {"captured_at": START - timedelta(seconds=6)},  # too old
        {"x_m": 500},  # off the route
        {"altitude_m": None},  # incomplete
        {"location": "east"},  # the name and position disagree
    ],
)
def test_bad_telemetry_matches_no_viewpoint(site, change):
    telemetry = telemetry_at(site, "plaza", START).model_copy(update=change)
    frame = FrameInput(
        id="f", stream_id="s", captured_at=START, source="text", telemetry=telemetry
    )
    assert match_viewpoint(site, frame) is None


def test_location_name_is_enough(site):
    telemetry = Telemetry(captured_at=START, location="plaza")
    frame = FrameInput(
        id="f", stream_id="s", captured_at=START, source="text", telemetry=telemetry
    )
    assert match_viewpoint(site, frame) == "plaza"


def test_patrol_route_changes_and_repeats(site):
    assert [patrol_viewpoint(site, t) for t in (0, 40, 70, 90, 106)] == [
        "plaza", "west", "east", "entrance", "plaza",
    ]  # fmt: skip


# Loitering


def test_unwatched_time_is_not_observed_time(run):
    run.send(0, RED, "plaza")
    run.send(480, RED, "plaza")
    [alert] = run.alerts("loitering")
    assert alert["status"] == "possible"
    assert alert["details"]["observed_seconds"] == 0
    assert alert["details"]["span_seconds"] == 480
    assert "may have stayed for at least 120 s" in alert["message"]


def test_failed_frame_breaks_observed_time(run):
    run.send_range(0, 50, RED, "plaza")
    run.send(51, "??? signal lost", "plaza")
    run.send_range(52, 120, RED, "plaza")
    [alert] = run.alerts("loitering")
    assert alert["status"] == "possible"
    assert alert["details"]["observed_seconds"] == 118


def test_possible_alert_becomes_confirmed(run):
    run.send_range(0, 50, RED, "plaza")
    run.send(51, "??? signal lost", "plaza")
    run.send_range(52, 125, RED, "plaza")
    [alert] = run.alerts("loitering")
    assert alert["status"] == "confirmed"


def test_two_matching_people_are_only_possible(run):
    run.send_range(0, 130, "Two people in red top standing near bollards", "plaza")
    [alert] = run.alerts("loitering")
    assert alert["status"] == "possible"
    assert alert["details"]["uncertain_link"]


def test_changing_group_is_not_one_person_loitering(run):
    for start, color in ((0, "red"), (60, "blue"), (120, "green")):
        text = f"Person in {color} top standing near bollards"
        run.send_range(start, start + 59, text, "plaza")
    assert run.alerts("loitering") == []


def test_person_who_left_starts_a_new_visit(run):
    run.send_range(0, 70, RED)
    run.send_range(71, 90, "No activity")
    run.send_range(91, 160, RED)
    assert run.alerts("loitering") == []
    assert len(run.visits("bollard_plaza")) == 2


def test_colour_describes_the_top_not_the_person():
    assert describe("person:red") == "person in a red top"
    assert describe("person:orange") == "person in an orange top"
    assert describe("person:unknown") == "person"
    assert describe("hand_truck:blue") == "blue hand truck"


# Repeat visits


def test_two_visits_do_not_reach_the_limit(run):
    run.send(0, CAR)
    run.send_range(1, 20, "No activity")
    run.send(21, CAR)
    assert len(run.visits("whole_site")) == 2
    assert run.alerts("frequency") == []


def test_short_run_of_misses_is_not_a_new_visit(run):
    run.send(0, CAR)
    run.send_range(1, 8, "No activity")  # a short run of missed detections
    run.send(9, CAR)
    [visit] = run.visits("whole_site")
    assert visit["segments"] == 1


def test_moving_between_zones_is_one_site_visit(run):
    run.send_range(0, 20, CAR)
    run.send_range(21, 40, "Grey car parked at shaded path")
    run.send_range(41, 60, CAR)
    assert len(run.visits("car_park_west")) == 2
    assert len(run.visits("whole_site")) == 1


def test_patrol_view_cannot_confirm_a_vehicle_left_the_site(run):
    run.send(0, CAR, "west")
    run.send_range(1, 30, "No activity", "west")
    run.send(31, CAR, "west")
    [visit] = run.visits("whole_site")
    assert visit["segments"] == 2


def test_match_in_unknown_zone_blocks_absence(run):
    run.send(0, CAR)
    run.send_range(1, 20, "Grey car")
    run.send(21, CAR)
    assert len(run.visits("whole_site")) == 1


def test_old_visits_leave_the_time_window(run):
    day = 24 * 60 * 60
    for start in (0, 100, day + 50):
        run.send(start, CAR)
        run.send_range(start + 1, start + 20, "No activity")
    assert len(run.visits("whole_site")) == 3
    assert run.alerts("frequency") == []


# Emergencies


def test_emergency_works_without_telemetry(run):
    [alert] = run.send(0, "Person lying on the ground", None)
    assert (alert.severity, alert.status, alert.zone) == ("critical", "unverified", "unknown")


def test_repeated_emergency_frames_update_one_alert(run):
    run.send_range(0, 5, "Person lying on the ground at car park (west)")
    [alert] = run.alerts("person_down")
    assert len(alert["frame_ids"]) == 6


def test_late_emergency_still_alerts_but_changes_no_visits(run):
    run.send(10, "No activity")
    assert run.send(5, "Person lying on the ground at car park (west)")
    assert run.store.visits("test") == []


# Storage and restarts


def test_duplicate_frame_is_ignored(run):
    run.send(0, CAR, frame_id="same")
    assert run.send(1, CAR, frame_id="same") == []
    assert len(run.store.search_events("test")) == 1


def test_restart_keeps_visits_and_alerts(run):
    run.send_range(0, 60, RED, "plaza")
    run.restart()
    run.send_range(61, 120, RED, "plaza")
    [alert] = run.alerts("loitering")
    assert alert["status"] == "confirmed"
    assert alert["details"]["observed_seconds"] == 120


def test_failed_save_can_be_retried(run, monkeypatch):
    run.send(0, RED, "plaza")
    save = run.store.save

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(run.store, "save", fail)
    with pytest.raises(OSError):
        run.send(1, RED, "plaza")
    monkeypatch.setattr(run.store, "save", save)
    run.send(1, RED, "plaza")
    [visit] = run.visits("bollard_plaza")
    assert visit["observed_seconds"] == 1


def test_search_by_time_and_object(run):
    run.send(0, CAR)
    run.send(60, "Blue truck parked at car park (east)")
    [truck] = run.store.search_events("test", kind="truck")
    assert (truck["frame_id"], truck["color"], truck["zone"]) == ("f60", "blue", "car_park_east")
    later = run.store.search_events("test", start=START + timedelta(seconds=30))
    assert [event["frame_id"] for event in later] == ["f60"]


# Text parser


def test_parser_reads_the_brief_style_text(site):
    [truck] = parse_text_frame("Blue Ford F150 at west car park", site).detections
    assert (truck.kind, truck.color, truck.zone) == (Kind.TRUCK, Color.BLUE, "car_park_west")


def test_parser_reads_several_sightings(site):
    text = "Two people in black top walking near bollards; silver car parked at shaded path."
    found = parse_text_frame(text, site).detections
    assert [d.subject for d in found] == ["person:black", "person:black", "car:grey"]
    assert found[0].activity == Activity.WALKING


@pytest.mark.parametrize("text", ["", "Dragon at plaza", "Blue car at the moon", "Car; ???"])
def test_parser_rejects_text_it_cannot_read(site, text):
    analysis = parse_text_frame(text, site)
    assert analysis.status == "failed"
    assert analysis.detections == []
