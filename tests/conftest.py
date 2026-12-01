from datetime import datetime, timedelta

import pytest

from drone_analyst.config import load_rules, load_site
from drone_analyst.models import FrameInput
from drone_analyst.pipeline import Pipeline
from drone_analyst.storage import Store
from drone_analyst.telemetry import telemetry_at
from drone_analyst.text_parser import parse_text_frame

START = datetime.fromisoformat("2026-12-01T14:00:00+05:30")


@pytest.fixture
def site():
    return load_site()


@pytest.fixture
def rules(site):
    return load_rules(site)


@pytest.fixture
def store():
    store = Store(":memory:")
    yield store
    store.close()


class Runner:
    def __init__(self, site, rules, store):
        self.site, self.rules, self.store = site, rules, store
        self.pipeline = Pipeline(site, rules, store, "test")

    def send(self, second, text, viewpoint="overview", frame_id=None):
        when = START + timedelta(seconds=second)
        frame = FrameInput(
            id=frame_id or f"f{second}",
            stream_id="test",
            captured_at=when,
            source="text",
            telemetry=telemetry_at(self.site, viewpoint, when) if viewpoint else None,
        )
        return self.pipeline.process(frame, parse_text_frame(text, self.site))

    def send_range(self, start, end, text, viewpoint="overview", every=1):
        for second in range(start, end + 1, every):
            self.send(second, text, viewpoint)

    def restart(self):
        self.pipeline = Pipeline(self.site, self.rules, self.store, "test")

    def alerts(self, rule):
        return [a for a in self.store.alerts("test") if a["rule"] == rule]

    def visits(self, zone):
        return [v for v in self.store.visits("test") if v["zone"] == zone]


@pytest.fixture
def run(site, rules, store):
    return Runner(site, rules, store)
