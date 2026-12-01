"""Compare alerts with coverage tracking on and off. Uses simulated text only.

Each case has a known truth, set before running. The drone only reports what its
current view can see. Run: uv run python evals/coverage_experiment.py
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from drone_analyst.config import load_rules, load_site
from drone_analyst.linking import ColorLinker
from drone_analyst.models import FrameInput
from drone_analyst.pipeline import prepare
from drone_analyst.rules import RuleEngine
from drone_analyst.telemetry import telemetry_at
from drone_analyst.text_parser import parse_text_frame
from drone_analyst.tracking import Tracker

START = datetime.fromisoformat("2026-12-01T10:00:00+05:30")
PERSON = "Person in red top standing near bollards"
CAR = "Grey car parked at car park (west)"
Spans = list[tuple[int, int]]


@dataclass
class Case:
    name: str
    rule: str
    text: str
    zone: str
    present: Spans  # the truth: seconds when the subject was there
    view: Callable[[int], str]
    seconds: int
    should_alert: bool
    failed: Spans = ()  # seconds when analysis failed


def inside(second: int, spans: Spans) -> bool:
    return any(start <= second <= end for start, end in spans)


def switch(first: str, second: str, every: int) -> Callable[[int], str]:
    return lambda t: first if (t // every) % 2 == 0 else second


def always(view: str) -> Callable[[int], str]:
    return lambda t: view


PLAZA, WEST = "bollard_plaza", "car_park_west"
CASES = [
    # Cases where coverage shouldn't change the result.
    Case("Stays 150 s, always watched", "loitering", PERSON, PLAZA,
         [(0, 150)], always("plaza"), 160, True),
    Case("Stays 90 s, always watched", "loitering", PERSON, PLAZA,
         [(0, 90)], always("plaza"), 160, False),
    Case("Three real visits, whole site watched", "frequency", CAR, WEST,
         [(0, 20), (50, 70), (100, 120)], always("overview"), 130, True),
    Case("Two real visits, whole site watched", "frequency", CAR, WEST,
         [(0, 20), (50, 70)], always("overview"), 130, False),
    # Cases where the drone looks away or analysis fails.
    Case("Stays 200 s, drone looks away for 20 s at a time", "loitering", PERSON, PLAZA,
         [(0, 200)], switch("plaza", "west", 20), 201, True),
    Case("Leaves and returns while the drone is away", "loitering", PERSON, PLAZA,
         [(0, 9), (140, 150)], lambda t: "west" if 10 <= t < 140 else "plaza", 151, False),
    Case("Car never leaves, drone looks away for 20 s at a time", "frequency", CAR, WEST,
         [(0, 200)], switch("west", "plaza", 20), 201, False),
    Case("Three real visits, partly watched", "frequency", CAR, WEST,
         [(0, 15), (45, 55), (85, 95)], switch("west", "plaza", 20), 100, True),
    Case("Car never leaves, two 15 s analysis failures", "frequency", CAR, WEST,
         [(0, 100)], always("overview"), 101, False, [(20, 34), (60, 74)]),
    Case("Stays 150 s, one 15 s analysis failure", "loitering", PERSON, PLAZA,
         [(0, 150)], always("plaza"), 151, True, [(60, 74)]),
]  # fmt: skip


def run(case: Case, coverage_aware: bool) -> str:
    site = load_site()
    rules = load_rules(site)
    tracker = Tracker(site, rules, coverage_aware=coverage_aware)
    engine, linker = RuleEngine(site, rules, tracker), ColorLinker()
    strongest = "none"
    for second in range(case.seconds):
        view = case.view(second)
        visible = case.zone in site.viewpoints[view].zones
        if inside(second, case.failed):
            text = "??? analysis failed"
        elif visible and inside(second, case.present):
            text = case.text
        else:
            text = "No activity"
        when = START + timedelta(seconds=second)
        frame = FrameInput(
            id=f"f{second}", stream_id="eval", captured_at=when, source="text",
            telemetry=telemetry_at(site, view, when),
        )  # fmt: skip
        item = linker.apply(prepare(site, frame, parse_text_frame(text, site)))
        for alert in engine.evaluate(item, tracker.update(item)):
            if alert.rule == case.rule and strongest != "confirmed":
                strongest = str(alert.status)
    return strongest


def main() -> None:
    totals = {
        name: {"false confirmed": 0, "false possible": 0, "missed": 0, "real: confirmed": 0,
               "real: possible": 0}
        for name in ("on", "off")
    }  # fmt: skip
    print("| Case | Should alert? | Coverage on | Coverage off |\n|---|---|---|---|")
    for case in CASES:
        results = {"on": run(case, True), "off": run(case, False)}
        for name, result in results.items():
            if not case.should_alert:
                key = None if result == "none" else f"false {result}"
            else:
                key = "missed" if result == "none" else f"real: {result}"
            if key:
                totals[name][key] += 1
        print(f"| {case.name} | {'yes' if case.should_alert else 'no'} "
              f"| {results['on']} | {results['off']} |")  # fmt: skip
    real = sum(case.should_alert for case in CASES)
    print(f"\n{real} cases should alert and {len(CASES) - real} shouldn't.")
    for name, counts in totals.items():
        print(f"Coverage {name}: {counts}")


main()
