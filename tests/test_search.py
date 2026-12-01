"""Check which frames are chosen for the search index. These tests don't use Weaviate."""

import pytest

from drone_analyst import search

CAR = "Grey car parked at car park (west)"


def seconds(store):
    return [e["frame_id"] for e in search.frames_to_index(store, "test")]


def test_repeated_descriptions_are_indexed_every_ten_seconds(run, store):
    run.send_range(0, 25, CAR)
    assert seconds(store) == ["f0", "f10", "f20"]


def test_every_change_is_indexed(run, store):
    run.send(0, CAR)
    run.send(1, "No activity")
    run.send(2, CAR)
    assert seconds(store) == ["f0", "f1", "f2"]


def test_failed_and_unusable_frames_are_not_indexed(run, store):
    run.send(0, "??? signal lost")
    run.send(1, "Image unusable")
    assert seconds(store) == []


def test_filter_details_are_saved(run, store):
    run.send(0, CAR)
    [entry] = search.frames_to_index(store, "test")
    assert (entry["kinds"], entry["colors"], entry["zones"]) == (
        ["car"], ["grey"], ["car_park_west"],
    )  # fmt: skip


def test_missing_settings_give_a_clear_error(monkeypatch):
    monkeypatch.setattr(search, "load_dotenv", lambda path: None)
    monkeypatch.delenv("WEAVIATE_URL", raising=False)
    monkeypatch.delenv("WEAVIATE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="WEAVIATE_URL, WEAVIATE_API_KEY"):
        search.connect()
