"""Zone boundaries and colour linking."""

from datetime import timedelta

import pytest
from conftest import START
from pydantic import ValidationError

from drone_analyst.config import Site
from drone_analyst.models import Analysis, Detection, FrameInput
from drone_analyst.pipeline import Pipeline
from drone_analyst.telemetry import telemetry_at

PLAZA = (442, 483)


@pytest.mark.parametrize(
    ("point", "zone"),
    [
        (PLAZA, "bollard_plaza"),
        ((800, 450), "shaded_path"),
        ((650, 200), "building_entrance"),
        ((715, 700), "car_park_west"),
        ((1070, 740), "car_park_east"),
        ((1500, 100), None),  # roof
    ],
)
def test_zone_comes_from_the_ground_point(site, point, zone):
    assert site.zone_at(*point) == zone


def test_zone_must_fit_inside_each_view_that_lists_it(site):
    data = site.model_dump()
    data["viewpoints"]["west"]["zones"].append("car_park_east")
    with pytest.raises(ValidationError, match="doesn't fit"):
        Site.model_validate(data)


class Video:
    def __init__(self, site, rules, store):
        self.args = (site, rules, store, "v")
        self.site, self.store = site, store
        self.restart()

    def restart(self):
        self.pipeline = Pipeline(*self.args)

    def send(self, second, *people):
        when = START + timedelta(seconds=second)
        frame = FrameInput(
            id=f"v{second}", stream_id="v", captured_at=when, source="video",
            telemetry=telemetry_at(self.site, "overview", when),
        )  # fmt: skip
        detections = [
            Detection(kind="person", color=color, zone=self.site.zone_at(x, y), x=x, y=y)
            for color, x, y in people
        ]
        self.pipeline.process(frame, Analysis(status="ok", detections=detections))

    def colors(self, second):
        sql = "SELECT color, raw_color FROM observations WHERE frame_id = ? ORDER BY id"
        return [tuple(row.values()) for row in self.store._rows(sql, (f"v{second}",))]


@pytest.fixture
def video(site, rules, store):
    return Video(site, rules, store)


def test_changing_colour_does_not_split_one_stay(video, store):
    for second in range(121):
        color = "multicolour" if second % 12 in (8, 9, 10, 11) else "red"
        video.send(second, (color, PLAZA[0] + second % 3, PLAZA[1]))
    [alert] = store.alerts("v")
    assert (alert["status"], alert["subject"]) == ("confirmed", "person:red")
    assert video.colors(9) == [("red", "multicolour")]  # the first answer is kept


def test_two_people_keep_their_own_colours(video):
    for second in range(5):
        video.send(second, ("red", 300, 480), ("blue", 500, 480))
    video.send(5, ("grey", 500, 480), ("grey", 300, 480))
    assert [color for color, _ in video.colors(5)] == ["blue", "red"]


def test_far_away_person_is_not_linked(video):
    video.send(0, ("red", *PLAZA))
    video.send(1, ("blue", 1500, 900))
    assert video.colors(1) == [("blue", "blue")]


def test_link_ends_after_five_seconds(video):
    video.send(0, ("red", *PLAZA))
    video.send(6, ("blue", *PLAZA))
    assert video.colors(6) == [("blue", "blue")]


def test_colour_links_survive_a_restart(video):
    for second, color in enumerate(["red", "red", "red", "blue", "blue"]):
        video.send(second, (color, *PLAZA))
    video.restart()
    video.send(5, ("blue", *PLAZA))  # a tie, 3 to 3, so it stays red
    video.send(6, ("blue", *PLAZA))  # blue now leads
    assert [video.colors(s)[0][0] for s in (5, 6)] == ["red", "blue"]
