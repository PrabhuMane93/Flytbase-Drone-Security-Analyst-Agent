"""Open the app with every scenario. The live model is never called."""

from contextlib import nullcontext

import pytest
from streamlit.testing.v1 import AppTest

from drone_analyst import search, vlm
from drone_analyst.config import ROOT

SCENARIOS = sorted(path.stem for path in (ROOT / "scenarios").glob("*.yaml"))


@pytest.fixture
def app(tmp_path, monkeypatch):
    def no_settings():
        raise RuntimeError("add these to .env: RUNPOD_API_KEY")

    monkeypatch.setenv("DRONE_ANALYST_DB", str(tmp_path / "security.db"))
    monkeypatch.setattr(vlm, "load_settings", no_settings)
    return AppTest.from_file(str(ROOT / "src/drone_analyst/app.py"), default_timeout=60)


def test_empty_app_explains_what_to_do(app):
    app.run()
    assert not app.exception
    assert "No patrols yet" in app.info[0].value


def test_every_scenario_opens_and_is_labelled_simulated(app):
    app.run()
    app.sidebar.button[0].click().run()
    assert list(app.sidebar.selectbox[0].options) == SCENARIOS
    for name in SCENARIOS:
        app.sidebar.selectbox[0].select(name).run()
        assert not app.exception, name
        assert app.warning[0].value.startswith("SIMULATED")


def test_event_log_shows_the_original_wording(app):
    app.run()
    app.sidebar.button[0].click().run()
    app.sidebar.selectbox[0].select("repeat_visits_confirmed").run()
    events = list(app.tabs[2].table[0].value.index)
    assert events[0] == "Blue Ford F150 spotted at Car park (west), 10:00:00"


def test_images_are_hidden_by_default(app):
    app.run()
    assert app.sidebar.toggle[0].value is True


def test_no_alerts_mentions_coverage(app):
    app.run()
    app.sidebar.button[0].click().run()
    app.sidebar.selectbox[0].select("loitering_below_limit").run()
    assert any("No alerts" in i.value and "observed" in i.value for i in app.info)


def test_meaning_search_shows_best_match_first(app, monkeypatch):
    class FakeIndex:
        def __init__(self, client):
            pass

        def search_text(self, stream_id, query):
            return [{"frame_id": f"{stream_id}-0000{n}"} for n in (5, 1)]

    monkeypatch.setattr(search, "connect", nullcontext)
    monkeypatch.setattr(search, "FrameIndex", FakeIndex)
    app.run()
    app.sidebar.button[0].click().run()
    app.sidebar.selectbox[0].select("person_down_emergency").run()
    app.radio[0].set_value("Meaning").run()
    box = next(t for t in app.text_input if t.label.startswith("What are"))
    box.input("someone collapsed")
    next(b for b in app.button if b.label == "Search").click().run()
    assert not app.exception
    ids = [c.value for c in app.tabs[3].caption if "view:" in c.value]
    assert ["00005" in ids[0], "00001" in ids[1]] == [True, True]


def test_meaning_search_failure_keeps_the_app_working(app, monkeypatch):
    def fail():
        raise RuntimeError("secret-url")

    monkeypatch.setattr(search, "connect", fail)
    app.run()
    app.sidebar.button[0].click().run()
    app.radio[0].set_value("Meaning").run()
    next(t for t in app.text_input if t.label.startswith("What are")).input("car")
    next(b for b in app.button if b.label == "Search").click().run()
    assert not app.exception
    [warning] = [w.value for w in app.warning if "Weaviate" in w.value]
    assert "secret-url" not in warning


def test_chat_is_unavailable_without_a_live_model(app):
    app.run()
    app.sidebar.button[0].click().run()
    assert any("need the live model" in w.value for w in app.warning)
    assert not app.chat_input
