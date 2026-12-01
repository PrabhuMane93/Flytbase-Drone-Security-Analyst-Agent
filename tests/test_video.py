"""Video and model-client tests. They use made-up images and a fake model."""

import json
from types import SimpleNamespace

import cv2
import httpx2  # used by the openai package
import numpy as np
import openai
import pytest
from conftest import START

from drone_analyst.cli import error_text
from drone_analyst.video import make_windows, sample_video
from drone_analyst.vlm import VlmAnalyzer, parse_window, window_schema


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (1920, 1080))
    assert writer.isOpened()
    for i in range(35):  # 7 seconds
        writer.write(np.full((1080, 1920, 3), i * 7, np.uint8))
    writer.release()
    return path


class FakeClient:
    """Return or raise each reply in turn, and save the requests."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = SimpleNamespace(content=reply)
        choice = SimpleNamespace(finish_reason="stop", message=message)
        return SimpleNamespace(choices=[choice], usage=None)


def reply(ids, point=(250, 500), usable=True, activity="standing"):
    detection = {
        "kind": "person", "color": "red", "activity": activity,
        "point_x": point[0], "point_y": point[1],
    }  # fmt: skip
    frames = [
        {"frame_id": i, "usable": usable, "description": "A person.", "detections": [detection]}
        for i in ids
    ]
    return json.dumps({"frames": frames})


@pytest.fixture
def window(video, site, tmp_path):
    frames = list(sample_video(video, site, "patrol", START, tmp_path / "frames", seconds=4))
    return make_windows(frames, size=4)[0]


def test_samples_one_frame_per_second(video, site, tmp_path):
    frames = list(sample_video(video, site, "fixed", START, tmp_path / "frames"))
    assert len(frames) == 7
    assert [(f.frame.captured_at - START).total_seconds() for f in frames] == list(range(7))
    assert cv2.imread(str(frames[0].path)).shape == (720, 1280, 3)
    # Each second should come from five source frames later (35 brightness levels).
    levels = [cv2.imread(str(f.path)).mean() for f in frames]
    assert levels == pytest.approx([i * 35 for i in range(7)], abs=6)


def test_can_start_partway_through(video, site, tmp_path):
    frames = list(sample_video(video, site, "fixed", START, tmp_path / "f", 3, 2))
    assert [f.frame.id for f in frames] == ["clip-fixed-00003", "clip-fixed-00004"]
    assert cv2.imread(str(frames[0].path)).mean() == pytest.approx(105, abs=6)


def test_patrol_only_saves_the_crop(window):
    assert {f.viewpoint for f in window} == {"plaza"}
    assert cv2.imread(str(window[0].path)).shape == (540, 960, 3)


def test_windows_do_not_mix_viewpoints():
    frames = [SimpleNamespace(viewpoint=v) for v in ["plaza"] * 6 + ["west"] * 3]
    assert len(make_windows(frames)) == 9  # one frame per request by default
    windows = make_windows(frames, size=4)
    assert [len(w) for w in windows] == [4, 2, 3]
    assert all(len({f.viewpoint for f in w}) == 1 for w in windows)


def test_missing_video_is_an_error(site, tmp_path):
    with pytest.raises(ValueError, match="could not open"):
        list(sample_video(tmp_path / "none.mp4", site, "fixed", START, tmp_path))


def test_schema_only_allows_these_frames_and_no_zone():
    schema = window_schema(["a", "b"])
    assert "zone" not in schema["$defs"]["VlmDetection"]["properties"]
    assert schema["$defs"]["VlmFrame"]["properties"]["frame_id"]["enum"] == ["a", "b"]


@pytest.mark.parametrize(
    "raw",
    ["not json", reply(["b", "a"]), reply(["a"]), reply(["a", "a"]), reply(["a", "b"], (1001, 0))],
)
def test_bad_model_output_is_rejected(raw, site):
    with pytest.raises(ValueError):
        parse_window(raw, ["a", "b"], site, "plaza")


@pytest.mark.parametrize(
    ("viewpoint", "point"),
    [("overview", (230, 444)), ("plaza", (460, 556))],  # the same spot in each view
)
def test_points_are_converted_to_the_full_frame(site, viewpoint, point):
    [analysis] = parse_window(reply(["a"], point), ["a"], site, viewpoint)
    [found] = analysis.detections
    assert (found.x, found.y) == pytest.approx((442, 480), abs=1)
    assert found.zone == "bollard_plaza"


def test_unusable_frame_drops_sightings_but_keeps_emergencies(site):
    down = reply(["a"], usable=False, activity="person_down")
    [normal] = parse_window(reply(["a"], usable=False), ["a"], site, "plaza")
    [urgent] = parse_window(down, ["a"], site, "plaza")
    assert (normal.status, normal.detections) == ("unusable", [])
    assert len(urgent.detections) == 1


def test_saved_output_can_be_replayed_without_a_model(site, window, tmp_path):
    ids = [f.frame.id for f in window]
    client = FakeClient(reply(ids))
    live = VlmAnalyzer(site, "m", tmp_path / "rec", client).analyze(window)
    recorded = VlmAnalyzer(site, "m", tmp_path / "rec").analyze(window)
    assert live == recorded
    assert len(client.requests) == 1
    images = [c for c in client.requests[0]["messages"][1]["content"] if c["type"] == "image_url"]
    assert len(images) == 4


def test_saved_output_is_not_reused_for_another_model(site, window, tmp_path):
    client = FakeClient(reply([f.frame.id for f in window]))
    VlmAnalyzer(site, "m", tmp_path / "rec", client).analyze(window)
    other = VlmAnalyzer(site, "other", tmp_path / "rec").analyze(window)
    assert {a.status for a in other} == {"failed"}


def test_invalid_output_is_retried_once(site, window, tmp_path):
    client = FakeClient("not json", reply([f.frame.id for f in window]))
    results = VlmAnalyzer(site, "m", tmp_path / "rec", client).analyze(window)
    assert {a.status for a in results} == {"ok"}


def with_detections(points, usable=True):
    data = json.loads(reply(["a"], usable=usable))
    [first] = data["frames"][0]["detections"]
    data["frames"][0]["detections"] = [first | {"point_x": x, "point_y": y} for x, y in points]
    return json.dumps(data)


def test_one_repeat_is_removed(site):
    raw = with_detections([(250, 500), (252, 501), (400, 500)])
    [analysis] = parse_window(raw, ["a"], site, "plaza")
    assert len(analysis.detections) == 2


@pytest.mark.parametrize(
    "points",
    [[(250, 500)] * 15, [(250, 500)] * 3, [(i * 50, 500) for i in range(15)]],
    ids=["same object 15 times", "same object 3 times", "full list"],
)
@pytest.mark.parametrize("usable", [True, False])
def test_repeated_objects_and_full_lists_are_rejected(site, points, usable):
    with pytest.raises(ValueError, match="repeated|full"):
        parse_window(with_detections(points, usable), ["a"], site, "plaza")


def test_retry_uses_a_different_temperature(site, window, tmp_path):
    client = FakeClient("not json", reply([f.frame.id for f in window]))
    VlmAnalyzer(site, "m", tmp_path / "rec", client).analyze(window)
    assert [request["temperature"] for request in client.requests] == [0, 0.4]


def test_two_failures_mark_every_frame_failed(site, window, tmp_path):
    client = FakeClient("not json", "not json")
    results = VlmAnalyzer(site, "m", tmp_path / "rec", client).analyze(window)
    assert [a.status for a in results] == ["failed"] * 4
    assert not list((tmp_path / "rec").rglob("*.json"))


def test_wrong_api_key_stops_the_run(site, window, tmp_path):
    response = httpx2.Response(401, request=httpx2.Request("POST", "https://example.test"))
    error = openai.AuthenticationError("bad key", response=response, body=None)
    with pytest.raises(openai.AuthenticationError):
        VlmAnalyzer(site, "m", tmp_path / "rec", FakeClient(error)).analyze(window)


def test_server_error_is_shown_without_the_key(monkeypatch):
    monkeypatch.setenv("RUNPOD_API_KEY", "fake-key")
    request = httpx2.Request("POST", "https://example.test")
    response = httpx2.Response(502, text="out of memory, fake-key", request=request)
    error = openai.InternalServerError("Error code: 502", response=response, body=None)
    assert error_text(error) == "Error code: 502\nout of memory, [key hidden]"


def test_deleting_a_stream_keeps_the_others(run, store, site, rules):
    run.send(0, "Person lying on the ground at car park (west)")
    store.delete_stream("other")
    assert store.alerts("test")
    store.delete_stream("test")
    assert store.alerts("test") == []
    assert store.search_events("test") == []
