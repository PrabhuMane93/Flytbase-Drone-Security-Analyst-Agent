"""Alert rules. Plain code makes every alert decision, not a model."""

from __future__ import annotations

from datetime import datetime, timedelta

from .config import FrequencyRule, Rules, Site
from .models import Activity, Alert, EvidenceStatus, ProcessedFrame
from .tracking import Tracker, Visit


def describe(subject: str) -> str:
    kind, color = subject.split(":", 1)
    kind = kind.replace("_", " ")
    if color == "unknown":
        return kind
    if kind == "person":  # the colour is their top, not the person
        article = "an" if color[0] in "aeiou" else "a"
        return f"person in {article} {color} top"
    return f"{color} {kind}"


def rule_name(rule: str) -> str:
    return "repeat visits" if rule == "frequency" else rule.replace("_", " ")


def sample_evenly(items: list[str], limit: int = 6) -> list[str]:
    """Keep the first and last items, plus evenly spaced ones between them."""
    if len(items) <= limit:
        return list(items)
    return [items[round(i * (len(items) - 1) / (limit - 1))] for i in range(limit)]


class RuleEngine:
    def __init__(self, site: Site, rules: Rules, tracker: Tracker):
        self.site = site
        self.rules = rules
        self.tracker = tracker
        self._frequency_incidents: dict[tuple[str, str, str], str] = {}
        self._emergencies: dict[str, tuple[str, datetime]] = {}

    def evaluate(self, item: ProcessedFrame, changed: list[Visit]) -> list[Alert]:
        alerts = self.emergencies(item)
        now = item.frame.captured_at
        for visit in changed:
            if visit.closed:
                continue
            is_zone = visit.zone in self.site.zones
            if visit.kind == "person" and is_zone and (alert := self._loitering(visit, now)):
                alerts.append(alert)
            for rule in self.rules.frequency:
                if visit.kind not in rule.kinds:
                    continue
                if visit.zone != rule.area if rule.area else not is_zone:
                    continue
                if alert := self._frequency(rule, visit, now):
                    alerts.append(alert)
        return alerts

    def emergencies(self, item: ProcessedFrame) -> list[Alert]:
        """One valid observation is enough, even if its zone is unknown."""
        alerts: dict[str, Alert] = {}
        now = item.frame.captured_at
        for detection in item.analysis.detections:
            if detection.activity != Activity.PERSON_DOWN:
                continue
            zone = detection.zone or "unknown"
            previous = self._emergencies.get(zone)
            repeat_after = self.rules.emergency.repeat_after_seconds
            if previous and abs((now - previous[1]).total_seconds()) <= repeat_after:
                alert_id = previous[0]
            else:
                alert_id = f"person_down|{zone}|{item.frame.id}"
            self._emergencies[zone] = (alert_id, now)
            alerts[zone] = Alert(
                id=alert_id,
                stream_id=item.frame.stream_id,
                rule="person_down",
                severity="critical",
                status=EvidenceStatus.UNVERIFIED,
                subject=detection.subject,
                zone=zone,
                raised_at=now,
                updated_at=now,
                message=f"Possible person on the ground ({self.site.place_name(zone)}). "
                "Unverified: check now.",
                frame_ids=[item.frame.id],
            )
        return list(alerts.values())

    def _loitering(self, visit: Visit, now: datetime) -> Alert | None:
        limit = self.rules.loitering.threshold_at(now, self.site.timezone)
        if visit.span_seconds < limit:
            return None
        confirmed = visit.observed_seconds >= limit and not visit.uncertain
        status = EvidenceStatus.CONFIRMED if confirmed else EvidenceStatus.POSSIBLE
        return Alert(
            id=f"loitering|{visit.id}",
            stream_id=visit.stream_id,
            rule="loitering",
            severity="high" if confirmed else "medium",
            status=status,
            subject=visit.subject,
            zone=visit.zone,
            raised_at=now,
            updated_at=now,
            message=(
                f"{status.value.capitalize()}: matching {describe(visit.subject)} "
                f"{'stayed' if confirmed else 'may have stayed'} for at least {limit:g} s "
                f"({self.site.place_name(visit.zone)}). Observed for "
                f"{visit.observed_seconds:g} s, with {visit.span_seconds:g} s between the first "
                "and last sightings."
            ),
            details={
                "threshold_seconds": limit,
                "observed_seconds": visit.observed_seconds,
                "span_seconds": visit.span_seconds,
                "uncertain_link": visit.uncertain,
            },
            frame_ids=sample_evenly(visit.frame_ids),
        )

    def _frequency(self, rule: FrequencyRule, visit: Visit, now: datetime) -> Alert | None:
        since = now - timedelta(hours=rule.window_hours)
        visits = self.tracker.history[(visit.subject, visit.zone)]
        confirmed = sum(v.first_seen > since for v in visits)
        segments = [(s, v) for v in visits for s in v.segments if s[0] > since]
        possible = len(segments)  # not a maximum: a gap can hide whole visits

        incident_key = (rule.name, visit.subject, visit.zone)
        if possible < rule.alert_at_visits:
            self._frequency_incidents.pop(incident_key, None)
            return None
        incident = self._frequency_incidents.setdefault(incident_key, visit.id)

        uncertain = any(v.uncertain for _, v in segments)
        is_confirmed = confirmed >= rule.alert_at_visits and not uncertain
        status = EvidenceStatus.CONFIRMED if is_confirmed else EvidenceStatus.POSSIBLE
        return Alert(
            id=f"frequency|{rule.name}|{incident}",
            stream_id=visit.stream_id,
            rule="frequency",
            severity="high" if is_confirmed else "medium",
            status=status,
            subject=visit.subject,
            zone=visit.zone,
            raised_at=now,
            updated_at=now,
            message=(
                f"{status.value.capitalize()}: matching {describe(visit.subject)} reached the "
                f"limit of {rule.alert_at_visits} visits ({self.site.place_name(visit.zone)}). "
                f"Confirmed visits: {confirmed}. Confirmed and possible visits: {possible}. "
                "This doesn't prove it's the same one."
            ),
            details={
                "rule_name": rule.name,
                "alert_at_visits": rule.alert_at_visits,
                "window_hours": rule.window_hours,
                "confirmed_visits": confirmed,
                "possible_visits": possible,
                "uncertain_link": uncertain,
            },
            frame_ids=[frame_id for (_, frame_id), _ in segments],
        )
