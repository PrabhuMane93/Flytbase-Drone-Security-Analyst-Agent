"""SQLite storage. This is the full record; Weaviate only holds a search index."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from .models import Alert, Analysis, Detection, EvidenceStatus, FrameInput, ProcessedFrame, Telemetry
from .tracking import Visit

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    id TEXT PRIMARY KEY, stream_id TEXT NOT NULL, captured_at TEXT NOT NULL,
    source TEXT NOT NULL, image_path TEXT, telemetry TEXT, viewpoint TEXT,
    description TEXT NOT NULL, analysis_status TEXT NOT NULL, error TEXT,
    late INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS frames_time ON frames(stream_id, captured_at);
CREATE TABLE IF NOT EXISTS frame_zones (
    frame_id TEXT NOT NULL REFERENCES frames(id), zone TEXT NOT NULL, state TEXT NOT NULL,
    PRIMARY KEY (frame_id, zone));
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY, frame_id TEXT NOT NULL REFERENCES frames(id),
    kind TEXT NOT NULL, color TEXT NOT NULL, activity TEXT NOT NULL, zone TEXT,
    label TEXT NOT NULL, x REAL, y REAL, raw_color TEXT);
CREATE INDEX IF NOT EXISTS observations_frame ON observations(frame_id);
CREATE INDEX IF NOT EXISTS observations_object ON observations(kind, color, zone);
CREATE TABLE IF NOT EXISTS visits (
    id TEXT PRIMARY KEY, stream_id TEXT NOT NULL, subject TEXT NOT NULL, zone TEXT NOT NULL,
    first_seen TEXT NOT NULL, last_seen TEXT NOT NULL, observed_seconds REAL NOT NULL,
    start_evidence TEXT NOT NULL, segments INTEGER NOT NULL, uncertain INTEGER NOT NULL,
    closed INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY, stream_id TEXT NOT NULL, rule TEXT NOT NULL, severity TEXT NOT NULL,
    status TEXT NOT NULL, subject TEXT NOT NULL, zone TEXT NOT NULL, raised_at TEXT NOT NULL,
    updated_at TEXT NOT NULL, message TEXT NOT NULL, details TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS alert_frames (
    alert_id TEXT NOT NULL REFERENCES alerts(id), frame_id TEXT NOT NULL REFERENCES frames(id),
    PRIMARY KEY (alert_id, frame_id));
CREATE TABLE IF NOT EXISTS actions (
    id TEXT PRIMARY KEY, stream_id TEXT NOT NULL, type TEXT NOT NULL, zone TEXT NOT NULL,
    reason TEXT NOT NULL, decision TEXT NOT NULL, decided_at TEXT NOT NULL);
"""


def utc(when: datetime) -> str:
    """Use one fixed-width UTC format, so text order matches time order."""
    return when.astimezone(UTC).isoformat(timespec="milliseconds")


class Store:
    def __init__(self, path: Path | str, read_only: bool = False):
        if read_only:
            uri = f"{Path(path).resolve().as_uri()}?mode=ro"
            self.db = sqlite3.connect(uri, uri=True)
            self.db.row_factory = sqlite3.Row
            return
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def has_frame(self, frame_id: str) -> bool:
        row = self.db.execute("SELECT 1 FROM frames WHERE id = ?", (frame_id,)).fetchone()
        return row is not None

    def save(self, item: ProcessedFrame, visits: list[Visit], alerts: list[Alert]) -> None:
        """Save one frame and everything it changed, or nothing at all."""
        frame, analysis = item.frame, item.analysis
        with self.db:
            self.db.execute(
                "INSERT INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    frame.id, frame.stream_id, utc(frame.captured_at), frame.source,
                    frame.image_path,
                    frame.telemetry.model_dump_json() if frame.telemetry else None,
                    item.viewpoint, analysis.description, analysis.status, analysis.error,
                    item.late,
                ),
            )  # fmt: skip
            self.db.executemany(
                "INSERT INTO frame_zones VALUES (?,?,?)",
                [(frame.id, zone, state) for zone, state in item.coverage.items()],
            )
            self.db.executemany(
                "INSERT INTO observations "
                "(frame_id, kind, color, activity, zone, label, x, y, raw_color) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (frame.id, d.kind, d.color, d.activity, d.zone, d.label, d.x, d.y, d.raw_color)
                    for d in analysis.detections
                ],
            )
            for visit in visits:
                self._save_visit(visit)
            for alert in alerts:
                self._save_alert(alert)

    def _save_visit(self, v: Visit) -> None:
        self.db.execute(
            "INSERT INTO visits VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
            "last_seen=excluded.last_seen, observed_seconds=excluded.observed_seconds, "
            "segments=excluded.segments, uncertain=excluded.uncertain, closed=excluded.closed",
            (
                v.id, v.stream_id, v.subject, v.zone, utc(v.first_seen), utc(v.last_seen),
                v.observed_seconds, v.start_evidence, len(v.segments), v.uncertain, v.closed,
            ),
        )  # fmt: skip

    def _save_alert(self, a: Alert) -> None:
        old = self.db.execute("SELECT status FROM alerts WHERE id = ?", (a.id,)).fetchone()
        # Keep the evidence that confirmed an alert. Later uncertainty can't downgrade it.
        if old and old["status"] == EvidenceStatus.CONFIRMED and a.status != old["status"]:
            return
        self.db.execute(
            "INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
            "severity=excluded.severity, status=excluded.status, updated_at=excluded.updated_at, "
            "message=excluded.message, details=excluded.details",
            (
                a.id, a.stream_id, a.rule, a.severity, a.status, a.subject, a.zone,
                utc(a.raised_at), utc(a.updated_at), a.message, json.dumps(a.details),
            ),
        )  # fmt: skip
        if a.rule != "person_down":  # emergencies keep every frame
            self.db.execute("DELETE FROM alert_frames WHERE alert_id = ?", (a.id,))
        self.db.executemany(
            "INSERT OR IGNORE INTO alert_frames VALUES (?,?)",
            [(a.id, frame_id) for frame_id in a.frame_ids],
        )

    def delete_stream(self, stream_id: str) -> None:
        """Remove one stream's records so it can be analysed again."""
        frames = "(SELECT id FROM frames WHERE stream_id = ?)"
        with self.db:
            self.db.execute(
                "DELETE FROM alert_frames WHERE alert_id IN "
                "(SELECT id FROM alerts WHERE stream_id = ?)",
                (stream_id,),
            )
            self.db.execute("DELETE FROM alerts WHERE stream_id = ?", (stream_id,))
            self.db.execute("DELETE FROM visits WHERE stream_id = ?", (stream_id,))
            self.db.execute(f"DELETE FROM observations WHERE frame_id IN {frames}", (stream_id,))
            self.db.execute(f"DELETE FROM frame_zones WHERE frame_id IN {frames}", (stream_id,))
            self.db.execute("DELETE FROM frames WHERE stream_id = ?", (stream_id,))

    def frames_for_replay(self, stream_id: str) -> list[ProcessedFrame]:
        """Rebuild saved frames in their original order, without late frames."""
        rows = self.db.execute(
            "SELECT * FROM frames WHERE stream_id = ? AND late = 0 ORDER BY captured_at, rowid",
            (stream_id,),
        ).fetchall()
        items = []
        for row in rows:
            coverage = self.db.execute(
                "SELECT zone, state FROM frame_zones WHERE frame_id = ?", (row["id"],)
            )
            found = self.db.execute(
                "SELECT kind, color, activity, zone, label, x, y, raw_color FROM observations "
                "WHERE frame_id = ? ORDER BY id",
                (row["id"],),
            )
            telemetry = row["telemetry"]
            items.append(
                ProcessedFrame(
                    frame=FrameInput(
                        id=row["id"],
                        stream_id=row["stream_id"],
                        captured_at=row["captured_at"],
                        source=row["source"],
                        image_path=row["image_path"],
                        telemetry=Telemetry.model_validate_json(telemetry) if telemetry else None,
                    ),
                    analysis=Analysis(
                        status=row["analysis_status"],
                        description=row["description"],
                        error=row["error"],
                        detections=[Detection(**dict(d)) for d in found],
                    ),
                    viewpoint=row["viewpoint"],
                    coverage={c["zone"]: c["state"] for c in coverage},
                )
            )
        return items

    # Read-only queries for the app and agent. All values are parameters.

    def search_events(
        self,
        stream_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        kind: str | None = None,
        color: str | None = None,
        zone: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        filters = {
            "f.stream_id = ?": stream_id,
            "f.captured_at >= ?": utc(start) if start else None,
            "f.captured_at <= ?": utc(end) if end else None,
            "o.kind = ?": kind,
            "o.color = ?": color,
            "o.zone = ?": zone,
        }
        used = {clause: value for clause, value in filters.items() if value is not None}
        where = f"WHERE {' AND '.join(used)} " if used else ""
        return self._rows(
            "SELECT f.id AS frame_id, f.stream_id, f.captured_at, f.description, f.image_path, "
            "o.kind, o.color, o.activity, o.zone, o.label "
            f"FROM observations o JOIN frames f ON f.id = o.frame_id {where}"
            "ORDER BY f.captured_at, o.id LIMIT ?",
            (*used.values(), max(1, min(limit, 5000))),
        )

    def sightings(self, stream_id: str) -> list[dict]:
        """Return every sighting in time order, with no limit."""
        return self._rows(
            "SELECT f.id AS frame_id, f.captured_at, o.kind, o.color, o.activity, o.zone, o.label "
            "FROM observations o JOIN frames f ON f.id = o.frame_id WHERE f.stream_id = ? "
            "ORDER BY f.captured_at, f.id, o.id",
            (stream_id,),
        )

    def all_frames(self, stream_id: str) -> list[dict]:
        return self._rows(
            "SELECT id AS frame_id, captured_at, description, analysis_status FROM frames "
            "WHERE stream_id = ? ORDER BY captured_at, id",
            (stream_id,),
        )

    def alerts(self, stream_id: str | None = None) -> list[dict]:
        rows = self._rows(
            "SELECT * FROM alerts WHERE (? IS NULL OR stream_id = ?) ORDER BY raised_at, id",
            (stream_id, stream_id),
        )
        for row in rows:
            row["details"] = json.loads(row["details"])
            frames = self._rows(
                "SELECT af.frame_id FROM alert_frames af JOIN frames f ON f.id = af.frame_id "
                "WHERE af.alert_id = ? ORDER BY f.captured_at, f.id",
                (row["id"],),
            )
            row["frame_ids"] = [frame["frame_id"] for frame in frames]
        return rows

    def visits(self, stream_id: str) -> list[dict]:
        return self._rows(
            "SELECT * FROM visits WHERE stream_id = ? ORDER BY first_seen, id", (stream_id,)
        )

    def coverage(self, stream_id: str, zone: str | None = None) -> list[dict]:
        return self._rows(
            "SELECT f.id AS frame_id, f.captured_at, z.zone, z.state FROM frame_zones z "
            "JOIN frames f ON f.id = z.frame_id WHERE f.stream_id = ? "
            "AND (? IS NULL OR z.zone = ?) ORDER BY f.captured_at, z.zone",
            (stream_id, zone, zone),
        )

    def streams(self) -> list[dict]:
        return self._rows(
            "SELECT stream_id, source, COUNT(*) AS frames, MIN(captured_at) AS start, "
            "MAX(captured_at) AS end FROM frames GROUP BY stream_id, source ORDER BY stream_id"
        )

    def frames(self, stream_id: str, frame_ids: list[str]) -> list[dict]:
        marks = ",".join("?" * len(frame_ids))
        return self._rows(
            "SELECT id AS frame_id, captured_at, viewpoint, description, analysis_status, "
            f"image_path FROM frames WHERE stream_id = ? AND id IN ({marks}) "
            "ORDER BY captured_at, id",
            (stream_id, *frame_ids),
        )

    def record_action(
        self, action_id: str, stream_id: str, kind: str, zone: str, reason: str, decision: str
    ) -> bool:
        """Save a decision once. Return False if this action was already saved."""
        with self.db:
            cursor = self.db.execute(
                "INSERT OR IGNORE INTO actions VALUES (?,?,?,?,?,?,?)",
                (action_id, stream_id, kind, zone, reason, decision, utc(datetime.now(UTC))),
            )
        return cursor.rowcount == 1

    def actions(self, stream_id: str) -> list[dict]:
        return self._rows(
            "SELECT * FROM actions WHERE stream_id = ? ORDER BY decided_at, id", (stream_id,)
        )

    def _rows(self, sql: str, values: tuple = ()) -> list[dict]:
        with closing(self.db.execute(sql, values)) as cursor:
            return [dict(row) for row in cursor.fetchall()]
