"""Streamlit app. Start it with: uv run streamlit run src/drone_analyst/app.py"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st
import weaviate

from drone_analyst.agent import ACTIONS, Analyst, make_chat_model, write_summary
from drone_analyst.config import ROOT, load_rules, load_site
from drone_analyst.models import Color, Kind
from drone_analyst.pipeline import Pipeline
from drone_analyst.reporting import (
    coverage_periods,
    event_log,
    object_inventory,
    summary_facts,
    template_summary,
)
from drone_analyst.rules import describe, rule_name, sample_evenly
from drone_analyst.scenario import load_scenario, scenario_frames
from drone_analyst.search import FrameIndex, connect
from drone_analyst.storage import Store
from drone_analyst.vlm import load_settings

DB = Path(os.getenv("DRONE_ANALYST_DB") or ROOT / "data" / "security.db")
CHAT_DB = DB.with_name("agent.db")
STATES = {
    "observed": ("Observed", "#2a78d6"),
    "unusable": ("Unusable", "#eb6834"),
    "unknown": ("Unknown", "#1baf7a"),
    "not_in_view": ("Not in view", "#d5d4cf"),
}
ICONS = {"critical": "🚨", "high": "🔴", "medium": "🟠"}
site = load_site()
TZ = ZoneInfo(site.timezone)


def load_scenarios() -> None:
    store = Store(DB)
    try:
        for path in sorted((ROOT / "scenarios").glob("*.yaml")):
            scenario = load_scenario(path)
            store.delete_stream(scenario.id)
            pipeline = Pipeline(site, load_rules(site), store, scenario.id)
            for frame, analysis in scenario_frames(scenario, site):
                pipeline.process(frame, analysis)
    finally:
        store.close()


@st.cache_resource
def get_analyst(stream_id: str, db: str) -> Analyst:
    return Analyst(make_chat_model(load_settings()), site, Path(db), stream_id, CHAT_DB)


def clock(text: str) -> str:
    return datetime.fromisoformat(text).astimezone(TZ).strftime("%d %b %H:%M:%S")


def show_frames(
    store: Store,
    stream_id: str,
    frame_ids: list[str],
    hide_images: bool,
    keep_order: bool = False,
) -> None:
    rows = store.frames(stream_id, frame_ids) if frame_ids else []
    if keep_order:  # best match first, instead of oldest first
        rows.sort(key=lambda row: frame_ids.index(row["frame_id"]))
    columns = st.columns(3)
    for i, row in enumerate(rows):
        with columns[i % 3].container(border=True):
            image = row["image_path"]
            if image and hide_images:
                st.caption("Image hidden")
            elif image and Path(image).exists():
                st.image(image)
            elif image:
                st.caption("Image not on this computer")
            st.markdown(f"**{clock(row['captured_at'])}**")
            st.text(row["description"] or f"Analysis {row['analysis_status']}")
            st.caption(f"`{row['frame_id']}` · view: {row['viewpoint'] or 'unknown'}")


def overview_tab(store: Store, stream_id: str, hide_images: bool) -> None:
    facts = summary_facts(store, site, stream_id)
    left, middle, right = st.columns(3)
    left.metric("Frames", facts["frames"])
    middle.metric("Alerts", len(facts["alerts"]))
    right.metric("Confirmed alerts", sum(a["status"] == "confirmed" for a in facts["alerts"]))

    st.subheader("Video summary")
    saved = st.session_state.setdefault("summaries", {})
    if st.button("Write summary with Qwen (live)"):
        try:
            with st.spinner("Asking Qwen. It may take a few minutes to load."):
                saved[stream_id] = write_summary(make_chat_model(load_settings()), facts)
        except RuntimeError as exc:
            st.warning(str(exc))
    text, by_model = saved.get(stream_id, (template_summary(facts), False))
    st.text(text)
    if by_model:
        st.caption(
            "Written by Qwen from saved facts. Code checked that its numbers appear in those "
            "facts, but that doesn't prove the summary is right."
        )
    else:
        st.caption("Written by code, not a model")

    st.subheader("Timeline")
    st.caption("Code splits the patrol into up to 12 equal parts. Sightings aren't visits.")
    for part in facts["timeline"]:
        seen = ", ".join(f"{name} ({n})" for name, n in part["sightings"].items())
        if part["other_object_types"]:
            seen += f", and {part['other_object_types']} more types"
        alerts = ", ".join(f"{n} {name}" for name, n in part["alerts"].items())
        title = f"{clock(part['period_start'])[-8:]} to {clock(part['period_end'])[-8:]} · "
        title += seen or "no recorded sightings"
        with st.expander(title + (f" · ⚠️ {alerts}" if alerts else "")):
            gaps = part["observed_frames_in_partly_seen_zones"]
            st.text(
                f"{part['frames']} frames, {part['failed_or_unusable']} failed or unusable.\n"
                + (
                    "Zones not fully observed: "
                    + "; ".join(f"{zone} ({n} of {part['frames']})" for zone, n in gaps.items())
                    if gaps
                    else "All zones were observed in every frame."
                )
            )
            frame_ids = [example["frame_id"] for example in part["examples"]]
            show_frames(store, stream_id, frame_ids, hide_images)

    actions = store.actions(stream_id)
    if actions:
        st.subheader("Action decisions (simulated)")
        st.dataframe(
            [
                {
                    "Time": clock(a["decided_at"]),
                    "Action": a["type"].replace("_", " "),
                    "Zone": site.place_name(a["zone"]),
                    "Decision": a["decision"],
                    "Reason": a["reason"],
                }
                for a in actions
            ],
            hide_index=True,
        )


def show_table(rows: list[dict]) -> None:
    first = next(iter(rows[0]))
    st.table(pd.DataFrame(rows).set_index(first))


def log_tab(store: Store, stream_id: str) -> None:
    st.caption(
        "Repeated sightings are grouped. A new entry starts after more than 10 seconds without "
        "a sighting. Entries aren't visits, because the drone may have looked away."
    )
    entries = event_log(store, site, stream_id)
    if not entries:
        st.info("No sightings were recorded. This doesn't prove that nothing was there.")
        return
    # A fixed table, because st.dataframe can shrink when it loads in a hidden tab.
    show_table(
        [
            {
                "Event": entry["event"],
                "Last seen": clock(entry["end"]),
                "Sightings": entry["sightings"],
                "Activity": ", ".join(a.replace("_", " ") for a in entry["activities"]),
                "First frame": entry["first_frame"],
            }
            for entry in entries
        ]
    )
    st.subheader("Objects seen")
    st.caption("Sightings aren't a count of different people or objects.")
    show_table(
        [
            {
                "Object": item["object"],
                "Sightings": item["sightings"],
                "Frames": item["frames"],
                "Most in one frame": item["most_in_one_frame"],
                "First seen": clock(item["first_seen"]),
                "Last seen": clock(item["last_seen"]),
                "Zones": ", ".join(site.place_name(zone) for zone in item["zones"]),
            }
            for item in object_inventory(store, site, stream_id)
        ]
    )


def alerts_tab(store: Store, stream_id: str, hide_images: bool) -> None:
    alerts = store.alerts(stream_id)
    if not alerts:
        st.info("No alerts. This only covers zones and times marked as observed.")
        return
    st.caption("Confirmed means the evidence meets the rule. It doesn't prove identity or intent.")
    order = {"critical": 0, "high": 1, "medium": 2}
    for alert in sorted(alerts, key=lambda a: (order[a["severity"]], a["raised_at"])):
        name = rule_name(alert["rule"]).capitalize()
        title = (
            f"{ICONS[alert['severity']]} {alert['severity'].capitalize()} · {name} · "
            f"{alert['status']} · {clock(alert['raised_at'])}"
        )
        with st.expander(title, expanded=alert["severity"] == "critical"):
            st.text(alert["message"])
            if alert["details"]:
                st.dataframe(
                    [
                        {"Detail": key.replace("_", " ").capitalize(), "Value": str(value)}
                        for key, value in alert["details"].items()
                    ],
                    hide_index=True,
                )
            show_frames(store, stream_id, sample_evenly(alert["frame_ids"]), hide_images)


def meaning_search(store: Store, stream_id: str, hide_images: bool) -> None:
    st.caption(
        "Weaviate ranks frame descriptions by meaning and keyword. It always shows the closest "
        "frames, even if none is a real match. It never triggers alerts."
    )
    with st.form("meaning"):
        query = st.text_input("What are you looking for?", placeholder="someone collapsed")
        submitted = st.form_submit_button("Search")
    if submitted and query.strip():
        try:
            with connect() as client:
                found = FrameIndex(client).search_text(stream_id, query.strip())
        except (RuntimeError, weaviate.exceptions.WeaviateBaseError) as exc:
            # Don't show the error itself, which could include connection details.
            st.warning(f"Weaviate search isn't available ({type(exc).__name__}). Use filters.")
            return
        if not found:
            st.info("No frames are indexed. Run: uv run drone-analyst index " + stream_id)
        show_frames(
            store, stream_id, [f["frame_id"] for f in found], hide_images, keep_order=True
        )


def search_tab(store: Store, stream_id: str, stream: dict, hide_images: bool) -> None:
    mode = st.radio("Search by", ["Filters", "Meaning"], horizontal=True)
    if mode == "Meaning":
        meaning_search(store, stream_id, hide_images)
        return
    first, second, third, fourth = st.columns(4)
    kind = first.selectbox("Object", [None, *Kind], format_func=lambda k: describe(f"{k}:unknown") if k else "Any")  # fmt: skip
    color = second.selectbox("Colour (a person's top)", [None, *Color], format_func=lambda c: c or "Any")  # fmt: skip
    zone = third.selectbox("Zone", [None, *site.zones], format_func=lambda z: site.place_name(z) if z else "Any")  # fmt: skip
    words = fourth.text_input("Words in the description").strip().lower()

    start = datetime.fromisoformat(stream["start"]).astimezone(TZ).replace(microsecond=0)
    end = datetime.fromisoformat(stream["end"]).astimezone(TZ).replace(microsecond=0)
    end += timedelta(seconds=1)
    chosen = st.slider(
        "Time", start, end, (start, end), step=timedelta(seconds=1), format="HH:mm:ss"
    )

    limit = 5000
    rows = store.search_events(stream_id, *chosen, kind, color, zone, limit)
    if len(rows) == limit:
        st.warning(f"Only the first {limit} sightings were checked. Choose a shorter time.")
    if words:
        rows = [r for r in rows if words in f"{r['description']} {r['label']}".lower()]
    frame_ids = list(dict.fromkeys(row["frame_id"] for row in rows))
    shown = sample_evenly(frame_ids, 12)
    st.write(f"{len(rows)} sightings in {len(frame_ids)} frames. Showing {len(shown)} frames.")
    st.caption("One person or vehicle can have many sightings. No match doesn't prove absence.")
    show_frames(store, stream_id, shown, hide_images)


def coverage_tab(store: Store, stream_id: str) -> None:
    periods = pd.DataFrame(coverage_periods(store, site, stream_id))
    periods["Zone"] = periods["zone"].map(site.place_name)
    periods["Coverage"] = periods["state"].map(lambda s: STATES[s][0])
    for column in ("start", "end"):
        # Altair shows times in the browser's time zone, so use the site's clock time.
        periods[column] = pd.to_datetime(periods[column]).dt.tz_localize(None)
    periods["end"] += pd.Timedelta(seconds=1)  # each frame covers one second
    used = [label for label, _ in STATES.values() if label in set(periods["Coverage"])]
    colors = {label: color for label, color in STATES.values()}

    zones = [zone.name for zone in site.zones.values()]
    y = alt.Y("Zone:N", sort=zones, title=None, axis=alt.Axis(labelLimit=240))
    bars = (
        alt.Chart(periods)
        .mark_bar(height=18)
        .encode(
            x=alt.X("start:T", title="Time", axis=alt.Axis(format="%H:%M:%S", grid=False)),
            x2="end:T",
            y=y,
            color=alt.Color(
                "Coverage:N",
                scale=alt.Scale(domain=used, range=[colors[label] for label in used]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                "Zone",
                "Coverage",
                alt.Tooltip("start:T", format="%H:%M:%S", title="From"),
                alt.Tooltip("end:T", format="%H:%M:%S", title="To"),
                alt.Tooltip("frames:Q", title="Frames"),
            ],
        )
    )
    chart = bars
    alerts = [
        {
            "Time": datetime.fromisoformat(a["raised_at"]).astimezone(TZ).replace(tzinfo=None),
            "Zone": name,
            "Alert": f"{a['status']} {rule_name(a['rule'])}",
        }
        for a in store.alerts(stream_id)
        # A whole-site alert gets a marker in each of its zones.
        for name in (
            [site.place_name(z) for z in site.areas[a["zone"]].zones]
            if a["zone"] in site.areas
            else [site.place_name(a["zone"])]
        )
        if name in zones
    ]
    if alerts:
        chart += (
            alt.Chart(pd.DataFrame(alerts))
            .mark_point(shape="triangle-down", size=130, filled=True, color="#0b0b0b",
                        stroke="#ffffff", strokeWidth=2)
            .encode(
                x="Time:T", y=y,
                tooltip=["Alert", "Zone", alt.Tooltip("Time:T", format="%H:%M:%S")],
            )
        )  # fmt: skip
    st.altair_chart(chart.properties(height=280), width="stretch")
    st.caption(
        "▼ shows when an alert was raised. Whole-site alerts appear in every zone. "
        "Only observed time can help show that something was absent. "
        "Some alerts may have no zone, so check the Alerts tab too."
    )
    with st.expander("Show as a table"):
        st.dataframe(periods[["Zone", "Coverage", "start", "end", "frames"]], hide_index=True)


def analyst_tab(store: Store, stream_id: str, hide_images: bool) -> None:
    st.caption(
        "LIVE model. Cited frames are checked against this turn's tool results. "
        "This doesn't prove that they support the answer."
    )
    try:
        analyst = get_analyst(stream_id, str(DB))
    except RuntimeError as exc:
        st.warning(f"New questions need the live model: {exc}")
        return

    # Keep the chat ID in the URL so a refresh doesn't lose a pending approval.
    thread = st.query_params.get("chat")
    if not thread:
        thread = st.query_params["chat"] = uuid.uuid4().hex
    history = st.session_state.setdefault("chats", {}).setdefault((stream_id, thread), [])
    for entry in history:
        with st.chat_message(entry["role"]):
            st.text(entry["text"])
            if entry.get("note"):
                st.info(entry["note"])
            if entry.get("frame_ids"):
                with st.expander("Frames"):
                    show_frames(store, stream_id, entry["frame_ids"][:12], hide_images)

    proposal = analyst.pending(thread)
    if proposal and proposal["type"] in ACTIONS:
        with st.container(border=True):
            action = proposal["type"].replace("_", " ").capitalize()
            st.markdown("**Approval needed (simulated action)**")
            st.text(f"{action}: {site.place_name(proposal['zone'])}\n{proposal['reason']}")
            approve, reject = st.columns(2)
            approved = approve.button("Approve", type="primary", width="stretch")
            rejected = reject.button("Reject", width="stretch")
        if approved or rejected:
            result = analyst.decide(approved, thread)
            history.append({"role": "assistant", "text": "Decision saved.", "note": result.note})
            st.rerun()

    question = st.chat_input("Ask about this patrol", disabled=proposal is not None)
    if question:
        history.append({"role": "user", "text": question})
        with st.spinner("Checking the evidence. The model may take a few minutes to load."):
            result = analyst.ask(question, thread)
        history.append(
            {
                "role": "assistant",
                "text": result.answer,
                "frame_ids": result.frame_ids,
                "note": result.note,
            }
        )
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")
    st.title("Drone Security Analyst")
    with st.sidebar:
        if st.button("Load simulated scenarios", width="stretch"):
            load_scenarios()
        hide_images = st.toggle(
            "Hide images", value=True, help="Keep this on when sharing. VIRAT limits sharing."
        )

    store = Store(DB)
    try:
        streams = {stream["stream_id"]: stream for stream in store.streams()}
        if not streams:
            st.info("No patrols yet. Load the simulated scenarios, or analyse a video first.")
            return
        stream_id = st.sidebar.selectbox("Patrol", list(streams))
        stream = streams[stream_id]
        if stream["source"] == "text":
            st.warning("SIMULATED: scripted text frames and simulated telemetry")
        elif stream_id.endswith("-patrol"):
            st.warning(
                "RECORDED results: simulated drone view from fixed-camera footage. "
                "Telemetry and clock times are simulated."
            )
        else:
            st.warning(
                "RECORDED results: fixed-camera footage, not a drone. "
                "Telemetry and clock times are simulated."
            )

        tabs = st.tabs(["Overview", "Alerts", "Event log", "Search", "Coverage", "Ask the analyst"])
        with tabs[0]:
            overview_tab(store, stream_id, hide_images)
        with tabs[1]:
            alerts_tab(store, stream_id, hide_images)
        with tabs[2]:
            log_tab(store, stream_id)
        with tabs[3]:
            search_tab(store, stream_id, stream, hide_images)
        with tabs[4]:
            coverage_tab(store, stream_id)
        with tabs[5]:
            analyst_tab(store, stream_id, hide_images)
    finally:
        store.close()


main()
