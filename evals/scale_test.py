"""Measure saving and search with many simulated frames. The model isn't included.

Run: uv run python evals/scale_test.py [frames]
"""

import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

from drone_analyst.config import load_rules, load_site
from drone_analyst.models import FrameInput
from drone_analyst.pipeline import Pipeline
from drone_analyst.storage import Store
from drone_analyst.telemetry import patrol_viewpoint, telemetry_at
from drone_analyst.text_parser import parse_text_frame

START = datetime.fromisoformat("2026-12-01T00:00:00+05:30")
SIGHTINGS = {
    "plaza": ["Person in red top standing near bollards", "No activity"],
    "west": ["Grey car parked at car park (west); person in blue top walking at west car park"],
    "east": ["No activity", "Blue truck driving at car park (east)"],
    "entrance": ["Person in white top walking at entrance", "No activity"],
}


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    site = load_site()
    rules = load_rules(site)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "scale.db"
        store = Store(path)
        pipeline = Pipeline(site, rules, store, "scale")
        times = []
        started = time.perf_counter()
        for second in range(count):
            view = patrol_viewpoint(site, second)
            options = SIGHTINGS[view]
            text = options[(second // 300) % len(options)]
            when = START + timedelta(seconds=second)
            frame = FrameInput(
                id=f"scale-{second:06d}", stream_id="scale", captured_at=when, source="text",
                telemetry=telemetry_at(site, view, when),
            )  # fmt: skip
            analysis = parse_text_frame(text, site)
            before = time.perf_counter()
            pipeline.process(frame, analysis)
            times.append((time.perf_counter() - before) * 1000)
        total = time.perf_counter() - started

        def query_ms(query) -> float:
            samples = []
            for _ in range(20):
                before = time.perf_counter()
                query()
                samples.append((time.perf_counter() - before) * 1000)
            return median(samples)

        tenth = max(1, count // 10)
        print(f"Frames: {count} ({count / 3600:.1f} simulated hours at 1 frame per second)")
        print(f"Total: {total:.1f} s, or {count / total:.0f} frames per second")
        print(f"Median time per frame: first 10% {median(times[:tenth]):.2f} ms, "
              f"last 10% {median(times[-tenth:]):.2f} ms")  # fmt: skip
        print(f"Slowest 1% of frames: over {sorted(times)[int(count * 0.99)]:.2f} ms")
        truck = query_ms(lambda: store.search_events("scale", kind="truck", limit=50))
        end = START + timedelta(seconds=count)
        recent = query_ms(
            lambda: store.search_events("scale", end - timedelta(minutes=10), end, limit=50)
        )
        print(f"Median search, trucks: {truck:.1f} ms. Last 10 minutes: {recent:.1f} ms")
        before = time.perf_counter()
        Pipeline(site, rules, store, "scale")
        print(f"Rebuild after a restart: {time.perf_counter() - before:.1f} s")
        store.close()
        print(f"Database size: {path.stat().st_size / 1e6:.1f} MB")


main()
