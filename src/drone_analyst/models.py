"""Shared data types. Both the text parser and the VLM produce these."""

from __future__ import annotations

from enum import StrEnum

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class Kind(StrEnum):
    PERSON = "person"
    CAR = "car"
    TRUCK = "truck"
    VAN = "van"
    BICYCLE = "bicycle"
    HAND_TRUCK = "hand_truck"
    BOX = "box"
    OTHER = "other"


class Color(StrEnum):
    BLACK = "black"
    WHITE = "white"
    GREY = "grey"
    RED = "red"
    ORANGE = "orange"
    YELLOW = "yellow"
    GREEN = "green"
    BLUE = "blue"
    BROWN = "brown"
    MULTI = "multicolour"  # such as a striped top
    UNKNOWN = "unknown"


class Activity(StrEnum):
    STANDING = "standing"
    WALKING = "walking"
    RUNNING = "running"
    SITTING = "sitting"
    CARRYING = "carrying"
    LOADING = "loading"
    PARKED = "parked"
    DRIVING = "driving"
    PERSON_DOWN = "person_down"
    UNKNOWN = "unknown"


class CoverageState(StrEnum):
    OBSERVED = "observed"
    UNUSABLE = "unusable"
    NOT_IN_VIEW = "not_in_view"
    UNKNOWN = "unknown"


class AnalysisStatus(StrEnum):
    OK = "ok"
    UNUSABLE = "unusable"  # the image was too poor to judge
    FAILED = "failed"  # the parser or model gave no valid result


class EvidenceStatus(StrEnum):
    POSSIBLE = "possible"
    CONFIRMED = "confirmed"
    UNVERIFIED = "unverified"


class Detection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Kind
    color: Color = Color.UNKNOWN  # for a person, the main colour of their top
    activity: Activity = Activity.UNKNOWN
    zone: str | None = None
    label: str = ""
    # Where it touches the ground, in full video frame pixels. Text frames have none.
    x: float | None = None
    y: float | None = None
    # The colour first reported, before positions were used to keep it consistent.
    raw_color: Color | None = None

    @property
    def subject(self) -> str:
        """Matching description. It never proves identity."""
        return f"{self.kind}:{self.color}"


class Analysis(BaseModel):
    status: AnalysisStatus
    description: str = ""
    detections: list[Detection] = Field(default_factory=list)
    error: str | None = None


class Telemetry(BaseModel):
    """Simulated drone telemetry. Positions are metres from a made-up origin."""

    captured_at: AwareDatetime
    x_m: float | None = None
    y_m: float | None = None
    altitude_m: float | None = None
    location: str | None = None


class FrameInput(BaseModel):
    id: str
    stream_id: str
    captured_at: AwareDatetime
    source: str  # "text" or "video"
    telemetry: Telemetry | None = None
    image_path: str | None = None


class ProcessedFrame(BaseModel):
    frame: FrameInput
    analysis: Analysis
    viewpoint: str | None
    coverage: dict[str, CoverageState]
    late: bool = False


class Alert(BaseModel):
    id: str  # also the duplicate key
    stream_id: str
    rule: str
    severity: str
    status: EvidenceStatus
    subject: str
    zone: str
    raised_at: AwareDatetime
    updated_at: AwareDatetime
    message: str
    details: dict = Field(default_factory=dict)
    frame_ids: list[str] = Field(default_factory=list)
