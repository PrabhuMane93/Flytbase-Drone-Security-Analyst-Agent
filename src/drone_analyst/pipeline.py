"""Turn one frame and its analysis into saved coverage, visits and alerts."""

from __future__ import annotations

from .config import Rules, Site
from .coverage import coverage_for, match_viewpoint
from .linking import ColorLinker
from .models import Alert, Analysis, FrameInput, ProcessedFrame
from .rules import RuleEngine
from .storage import Store
from .tracking import Tracker


def prepare(
    site: Site, frame: FrameInput, analysis: Analysis, late: bool = False
) -> ProcessedFrame:
    """Add coverage, and remove any zone this viewpoint can't see."""
    viewpoint = match_viewpoint(site, frame)
    visible = set(site.viewpoints[viewpoint].zones) if viewpoint else set()
    detections = [
        d if d.zone in visible else d.model_copy(update={"zone": None})
        for d in analysis.detections
    ]
    return ProcessedFrame(
        frame=frame,
        analysis=analysis.model_copy(update={"detections": detections}),
        viewpoint=viewpoint,
        coverage=coverage_for(site, viewpoint, analysis.status),
        late=late,
    )


class Pipeline:
    """Handles one stream. Saved frames are replayed so a restart can continue."""

    def __init__(self, site: Site, rules: Rules, store: Store, stream_id: str):
        self.site = site
        self.store = store
        self.stream_id = stream_id
        self._rules = rules
        self._rebuild()

    def _rebuild(self) -> None:
        self.linker = ColorLinker()
        self.tracker = Tracker(self.site, self._rules)
        self.engine = RuleEngine(self.site, self._rules, self.tracker)
        for item in self.store.frames_for_replay(self.stream_id):
            item = self.linker.apply(item)
            self.engine.evaluate(item, self.tracker.update(item))

    def process(self, frame: FrameInput, analysis: Analysis) -> list[Alert]:
        if frame.stream_id != self.stream_id:
            raise ValueError(f"expected stream {self.stream_id}, got {frame.stream_id}")
        if self.store.has_frame(frame.id):
            return []  # duplicate frame

        last = self.tracker.last_time
        late = last is not None and frame.captured_at < last
        item = prepare(self.site, frame, analysis, late)
        if late:
            # Too late to change visits, but an emergency must still raise an alert.
            alerts = self.engine.emergencies(item)
            self.store.save(item, [], alerts)
            return alerts

        try:
            item = self.linker.apply(item)
            visits = self.tracker.update(item)
            alerts = self.engine.evaluate(item, visits)
            self.store.save(item, visits, alerts)
        except Exception:
            self._rebuild()  # drop changes that weren't saved
            raise
        return alerts
