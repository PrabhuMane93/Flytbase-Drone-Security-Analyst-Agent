"""Command line: run scenarios, analyse video and check the model connection."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import openai
import weaviate
from dotenv import load_dotenv

from .config import ROOT, load_rules, load_site
from .models import Alert, Analysis, AnalysisStatus, FrameInput
from .pipeline import Pipeline
from .reporting import event_log
from .scenario import load_scenario, scenario_frames
from .search import FrameIndex, connect
from .storage import Store
from .video import make_windows, sample_video
from .vlm import VlmAnalyzer, check_model, load_settings, make_client

DATA = ROOT / "data"


def show_new(alerts: list[Alert], shown: dict[str, str]) -> None:
    """Print each alert when it starts and when its status changes."""
    for alert in alerts:
        if shown.get(alert.id) in (alert.status, "confirmed"):
            continue
        shown[alert.id] = alert.status
        print(f"[{alert.severity.upper()}] {alert.raised_at:%H:%M:%S} {alert.message}")


def run_frames(pipeline: Pipeline, frames) -> None:
    shown: dict[str, str] = {}
    counts = {status: 0 for status in AnalysisStatus}
    item: tuple[FrameInput, Analysis]
    for item in frames:
        frame, analysis = item
        counts[analysis.status] += 1
        show_new(pipeline.process(frame, analysis), shown)
    print("Frames: " + ", ".join(f"{count} {status}" for status, count in counts.items()))
    if not shown:
        print("No alerts. This only covers the zones and times marked as observed.")


def show_log(store: Store, stream_id: str, limit: int | None = None) -> None:
    entries = event_log(store, load_site(), stream_id)
    print(f"\nEvent log ({len(entries)} entries; repeated sightings are grouped):")
    for entry in entries[:limit]:
        print(f"  {entry['event']}  [{entry['sightings']} sightings, {entry['first_frame']}]")
    if limit is not None and len(entries) > limit:
        print(f"  ... {len(entries) - limit} more. Run: uv run drone-analyst log {stream_id}")


def run_log(args: argparse.Namespace) -> None:
    store = Store(args.db)
    try:
        known = [stream["stream_id"] for stream in store.streams()]
        if args.stream not in known:
            raise ValueError(f"unknown patrol. Choose from: {', '.join(known) or 'none yet'}")
        show_log(store, args.stream)
    finally:
        store.close()


def run_scenario(args: argparse.Namespace) -> None:
    site = load_site()
    scenario = load_scenario(args.path)
    store = Store(args.db)
    try:
        store.delete_stream(scenario.id)
        print(f"SIMULATED: {scenario.description}")
        pipeline = Pipeline(site, load_rules(site), store, scenario.id)
        run_frames(pipeline, scenario_frames(scenario, site))
        show_log(store, scenario.id, limit=10)
    finally:
        store.close()


def run_video(args: argparse.Namespace) -> None:
    site = load_site()
    rules = load_rules(site)
    if args.recorded:
        load_dotenv(ROOT / ".env")
        model, client = os.getenv("VLM_MODEL") or "Qwen/Qwen3.5-9B", None
    else:
        settings = load_settings()
        model, client = settings.model, make_client(settings)

    frames = list(
        sample_video(
            args.path, site, args.mode, args.start_time, DATA / "frames", args.start, args.seconds
        )
    )
    if not frames:
        raise ValueError("no frames found in that part of the video")
    windows = make_windows(frames)
    source = "RECORDED model output" if args.recorded else "LIVE model"
    view = "simulated drone view from fixed-camera footage" if args.mode == "patrol" else "fixed view"
    print(f"{source}, {view}: {len(frames)} frames in {len(windows)} requests")

    analyzer = VlmAnalyzer(site, model, DATA / "recorded", client)
    # Finish the first window alone, so setup errors appear before we send the rest
    # or replace earlier results.
    first = analyzer.analyze(windows[0])
    if client and all(a.status == AnalysisStatus.FAILED for a in first):
        raise RuntimeError(f"the first model request failed: {first[0].error}")

    store = Store(args.db)
    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        stream_id = frames[0].frame.stream_id
        store.delete_stream(stream_id)
        pipeline = Pipeline(site, rules, store, stream_id)
        # Requests run in parallel, but map() returns results in time order.
        rest = pool.map(analyzer.analyze, windows[1:])

        def results():
            yield from zip((f.frame for f in windows[0]), first, strict=True)
            for window, analyses in zip(windows[1:], rest, strict=True):
                yield from zip((f.frame for f in window), analyses, strict=True)

        run_frames(pipeline, results())
        show_log(store, stream_id, limit=10)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        store.close()


def run_check(args: argparse.Namespace) -> None:
    settings = load_settings()
    print(f"Checking {settings.model} with a made-up image. The first request may take minutes.")
    results = check_model(make_client(settings), settings.model)
    for name, result in results.items():
        print(f"{name}: {result}")
    if not all(result.startswith("OK") for result in results.values()):
        raise RuntimeError("the model check failed")


def run_index(args: argparse.Namespace) -> None:
    store = Store(args.db)
    try:
        known = [stream["stream_id"] for stream in store.streams()]
        if args.stream not in known:
            raise ValueError(f"unknown patrol. Choose from: {', '.join(known) or 'none yet'}")
        with connect() as client:
            count = FrameIndex(client).index_stream(store, args.stream)
        print(f"Indexed {count} frames from {args.stream}. No images were uploaded.")
    finally:
        store.close()


def error_text(exc: Exception) -> str:
    """Include the server's explanation, which RunPod puts in the body. Never show the key."""
    text = str(exc)
    if isinstance(exc, openai.APIStatusError) and exc.response.text not in text:
        text = f"{text}\n{exc.response.text[:3000]}"
    for name in ("RUNPOD_API_KEY", "WEAVIATE_API_KEY"):
        if key := os.getenv(name):
            text = text.replace(key, "[key hidden]")
    return text


def aware_time(text: str) -> datetime:
    when = datetime.fromisoformat(text)
    if when.tzinfo is None:
        raise argparse.ArgumentTypeError("include a time zone, such as +05:30")
    return when


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(prog="drone-analyst", description=__doc__)
    parser.add_argument("--db", type=Path, default=DATA / "security.db")
    commands = parser.add_subparsers(required=True)

    scenario = commands.add_parser("scenario", help="run a scripted text scenario")
    scenario.add_argument("path", type=Path)
    scenario.set_defaults(run=run_scenario)

    video = commands.add_parser("video", help="analyse a video; replaces its earlier results")
    video.add_argument("path", type=Path)
    video.add_argument("--mode", choices=["fixed", "patrol"], default="fixed")
    video.add_argument("--start", type=int, default=0, help="first second to analyse")
    video.add_argument("--seconds", type=positive, help="how many seconds to analyse")
    video.add_argument("--workers", type=positive, default=16, help="parallel model requests")
    video.add_argument("--recorded", action="store_true", help="only use saved model output")
    video.add_argument(
        "--start-time",
        type=aware_time,
        default="2026-12-01T10:00:00+05:30",
        help="simulated time at second 0 (the real recording time is unknown)",
    )
    video.set_defaults(run=run_video)

    check = commands.add_parser("check-model", help="test the model without real footage")
    check.set_defaults(run=run_check)

    log = commands.add_parser("log", help="show one patrol's event log")
    log.add_argument("stream", help="patrol ID")
    log.set_defaults(run=run_log)

    index = commands.add_parser("index", help="send one patrol's descriptions to Weaviate")
    index.add_argument("stream", help="patrol ID")
    index.set_defaults(run=run_index)

    args = parser.parse_args()
    try:
        args.run(args)
    except (
        OSError,
        RuntimeError,
        ValueError,
        openai.OpenAIError,
        weaviate.exceptions.WeaviateBaseError,
    ) as exc:
        sys.exit(f"Error: {error_text(exc)}")
