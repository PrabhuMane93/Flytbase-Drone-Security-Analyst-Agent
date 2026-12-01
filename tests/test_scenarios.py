"""Run each scripted scenario and compare it with its expected alerts."""

import pytest

from drone_analyst.config import ROOT
from drone_analyst.pipeline import Pipeline
from drone_analyst.scenario import load_scenario, scenario_frames

PATHS = sorted((ROOT / "scenarios").glob("*.yaml"))


def test_scenarios_exist():
    assert PATHS


@pytest.mark.parametrize("path", PATHS, ids=lambda path: path.stem)
def test_scenario(path, site, rules, store):
    scenario = load_scenario(path)
    pipeline = Pipeline(site, rules, store, scenario.id)
    for frame, analysis in scenario_frames(scenario, site):
        pipeline.process(frame, analysis)

    alerts = store.alerts(scenario.id)
    assert {a["rule"]: a["status"] for a in alerts} == scenario.expected
    assert len(alerts) == len(scenario.expected), "duplicate alerts"
    assert all(a["frame_ids"] for a in alerts), "every alert needs evidence"
