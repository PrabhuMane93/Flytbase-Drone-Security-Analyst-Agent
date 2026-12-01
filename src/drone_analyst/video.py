"""Sample video frames and create the fixed or simulated drone view.

The patrol view is a moving crop of fixed-camera footage. It creates real
coverage gaps, but doesn't copy drone flight, height changes or motion blur.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby
from pathlib import Path
from typing import Literal

import cv2

from .config import Site
from .models import FrameInput
from .telemetry import patrol_viewpoint, telemetry_at

Mode = Literal["fixed", "patrol"]
MAX_WIDTH = 1280
# In our VIRAT test, Qwen often copied one answer to all the frames in a group of four.
WINDOW_SIZE = 1


@dataclass(frozen=True)
class VideoFrame:
    frame: FrameInput
    viewpoint: str
    path: Path


def sample_video(
    video: Path,
    site: Site,
    mode: Mode,
    start_time: datetime,
    out_dir: Path,
    first_second: int = 0,
    seconds: int | None = None,
) -> Iterator[VideoFrame]:
    """Save and return one frame per second. The model only sees these images."""
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            raise ValueError(f"could not open video: {video}")
        stream_id = f"{video.stem}-{mode}"
        folder = out_dir / stream_id
        folder.mkdir(parents=True, exist_ok=True)

        second = first_second
        next_index = round(second * fps)
        if next_index:
            capture.set(cv2.CAP_PROP_POS_FRAMES, next_index)
        index = next_index
        while seconds is None or second < first_second + seconds:
            while index < next_index:
                if not capture.grab():
                    return
                index += 1
            ok, image = capture.read()
            if not ok:
                return
            index += 1

            viewpoint = "overview" if mode == "fixed" else patrol_viewpoint(site, second)
            x, y, width, height = site.viewpoints[viewpoint].crop
            if y + height > image.shape[0] or x + width > image.shape[1]:
                raise ValueError(f"the {viewpoint} crop doesn't fit this {image.shape[:2]} video")
            view = image[y : y + height, x : x + width]
            if width > MAX_WIDTH:
                size = (MAX_WIDTH, round(height * MAX_WIDTH / width))
                view = cv2.resize(view, size, interpolation=cv2.INTER_AREA)

            frame_id = f"{stream_id}-{second:05d}"
            path = folder / f"{frame_id}.jpg"
            if not cv2.imwrite(str(path), view, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                raise OSError(f"could not save {path}")
            when = start_time + timedelta(seconds=second)
            frame = FrameInput(
                id=frame_id,
                stream_id=stream_id,
                captured_at=when,
                source="video",
                telemetry=telemetry_at(site, viewpoint, when),
                image_path=str(path),
            )
            yield VideoFrame(frame, viewpoint, path)
            second += 1
            next_index = round(second * fps)
    finally:
        capture.release()


def make_windows(
    frames: list[VideoFrame], size: int = WINDOW_SIZE
) -> list[list[VideoFrame]]:
    """Group up to `size` frames, without mixing viewpoints."""
    windows = []
    for _, group in groupby(frames, key=lambda f: f.viewpoint):
        same_view = list(group)
        windows += [
            same_view[i : i + size] for i in range(0, len(same_view), size)
        ]
    return windows
