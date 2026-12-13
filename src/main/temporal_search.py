"""Interpret common time questions and score dated evidence inside the candidate set."""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from main.temporal import (
    DATE_EXPRESSION,
    DateWindow,
    TemporalDetails,
    parse_date_window,
)

_DATE = rf"({DATE_EXPRESSION})(?![\w/-])"
_DAY = timedelta(days=1)
_NEUTRAL = 0.5


class TemporalSearch(BaseModel):
    """Let callers override inference or supply inclusive calendar bounds."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal["none", "current", "historical", "range", "earliest", "latest"]
    start: date | None = None
    end: date | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        """Require at least one bound for ranges and reject reversed dates."""
        if self.intent == "range":
            if self.start is None and self.end is None:
                raise ValueError("Provide a start or end date for a temporal range")
            if (
                self.start is not None
                and self.end is not None
                and self.end < self.start
            ):
                raise ValueError("The temporal range end precedes its start")
        elif self.start is not None or self.end is not None:
            raise ValueError("Date bounds are supported for range intent")
        return self


def infer_temporal_search(query: str, today: date) -> TemporalSearch:
    """Recognize common date and sequencing cues without another model call."""
    text = " ".join(query.casefold().split())
    if re.search(r"\bas of today\b", text):
        return TemporalSearch(intent="current")
    interval = re.search(
        rf"\b(?:between {_DATE} and {_DATE}|from {_DATE} (?:to|through) {_DATE})", text
    )
    if interval:
        first, last = [value for value in interval.groups() if value is not None]
        first_window = parse_date_window(first, today)
        last_window = parse_date_window(last, today)
        if first_window and last_window and first_window.earliest < last_window.before:
            return TemporalSearch(
                intent="range",
                start=first_window.earliest,
                end=last_window.before - _DAY,
            )
        return TemporalSearch(intent="none")
    timed = re.search(
        rf"\b(as of|on|in|during|since|before|after|until|through) {_DATE}", text
    )
    if timed:
        relation, phrase = timed.groups()
        window = parse_date_window(phrase, today)
        if window is None:
            return TemporalSearch(intent="none")
        if relation in {"before", "until", "through"}:
            end = window.earliest if relation == "before" else window.before
            if end > date.min:
                return TemporalSearch(intent="range", end=end - _DAY)
            return TemporalSearch(intent="none")
        if relation in {"after", "since"}:
            start = window.before if relation == "after" else window.earliest
            return TemporalSearch(intent="range", start=start)
        return TemporalSearch(
            intent="range", start=window.earliest, end=window.before - _DAY
        )
    if re.search(r"\b(?:currently|current|right now|now|at present)\b", text):
        return TemporalSearch(intent="current")
    relative = re.search(
        r"\b(?:yesterday|today|tomorrow|(?:last|this|next) (?:week|month|year)"
        r"|\d{1,4} (?:days?|weeks?) ago)\b",
        text,
    )
    if relative:
        window = parse_date_window(relative[0], today)
        if window:
            return TemporalSearch(
                intent="range", start=window.earliest, end=window.before - _DAY
            )
    if re.search(
        r"\b(?:earliest|oldest|happened first|came first|occurred first)\b", text
    ):
        return TemporalSearch(intent="earliest")
    if re.search(
        r"\b(?:latest|most recent|happened last|came last|occurred last)\b", text
    ):
        return TemporalSearch(intent="latest")
    if re.search(
        r"\b(?:former|formerly|previously|previous|used to|historical|in the past)\b|\bbefore[?.!]*$",
        text,
    ):
        return TemporalSearch(intent="historical")
    return TemporalSearch(intent="none")


def temporal_scores(
    search: TemporalSearch, facts: Sequence[TemporalDetails | None], today: date
) -> list[float | None]:
    """Score time as soft evidence, leaving unknown or overlapping dates neutral."""
    if search.intent == "none":
        return [None] * len(facts)
    if search.intent in {"earliest", "latest"}:
        return list(_order_scores(facts, latest=search.intent == "latest"))
    if search.intent == "range":
        return [_range_score(fact, search) for fact in facts]
    if search.intent == "current":
        return [_current_score(fact, today) for fact in facts]
    return [_historical_score(fact, today) for fact in facts]


def _current_score(fact: TemporalDetails | None, today: date) -> float:
    """Prefer explicit ongoing states while keeping conflicting assertions visible."""
    if fact is None:
        return _NEUTRAL
    if fact.start and fact.start.earliest > today and not fact.start.approximate:
        return 0.0
    if fact.end and fact.end.before <= today and not fact.end.approximate:
        return 0.0
    if fact.status == "completed":
        return 0.0
    if fact.kind == "state" and fact.status == "ongoing":
        if fact.observed_on is not None and fact.observed_on > today:
            return _NEUTRAL
        return 1.0
    return _NEUTRAL


def _historical_score(fact: TemporalDetails | None, today: date) -> float:
    """Favor ended states and past events without treating recent capture as recent fact."""
    if fact is None:
        return _NEUTRAL
    if fact.status == "completed" and (
        fact.start is None or fact.start.earliest <= today
    ):
        return 1.0
    if fact.kind != "state" and fact.start and fact.start.before <= today:
        return 0.7 if fact.start.approximate else 1.0
    return _NEUTRAL


def _range_score(fact: TemporalDetails | None, search: TemporalSearch) -> float:
    """Use effective date overlap and never treat an undated report as a dated event."""
    if fact is None:
        return _NEUTRAL
    low = search.start or date.min
    high = search.end or date.max
    start = fact.start
    end = fact.end
    if fact.kind != "state":
        event = start or end
        if event is None:
            return _NEUTRAL
        overlaps = event.earliest <= high and event.before > low
        if event.approximate:
            return 0.65 if overlaps else _NEUTRAL
        if not overlaps:
            return 0.0
        if low <= event.earliest and event.before - _DAY <= high:
            return 1.0
        return 0.7

    if start and not start.approximate and start.earliest > high:
        return 0.0
    if end and not end.approximate and end.before <= low:
        return 0.0
    if (
        fact.status == "ongoing"
        and fact.observed_on
        and low <= fact.observed_on <= high
    ):
        return 1.0
    active_from = start.before - _DAY if start and not start.approximate else None
    active_to = (
        end.earliest
        if end and not end.approximate
        else fact.observed_on if fact.status == "ongoing" else None
    )
    if active_from and active_to and max(active_from, low) <= min(active_to, high):
        return 1.0
    if start and start.earliest <= high and start.before > low:
        return 0.65
    if end and end.earliest <= high and end.before > low:
        return 0.65
    return _NEUTRAL


def _order_scores(
    facts: Sequence[TemporalDetails | None], *, latest: bool
) -> list[float]:
    """Order definite evidence and give overlapping date windows no advantage over one another."""
    windows: list[DateWindow | None] = []
    for fact in facts:
        window = (
            ((fact.end or fact.start) if latest else (fact.start or fact.end))
            if fact
            else None
        )
        windows.append(window if window and not window.approximate else None)
    distinct = {window for window in windows if window is not None}
    if len(distinct) < 2:
        return [_NEUTRAL] * len(facts)
    begins = sorted(window.earliest for window in distinct)
    ends = sorted(window.before for window in distinct)
    scale = len(distinct) - 1
    scores = []
    for window in windows:
        if window is None:
            scores.append(_NEUTRAL)
            continue
        earlier = bisect_right(ends, window.earliest)
        later = len(begins) - bisect_left(begins, window.before)
        delta = earlier - later if latest else later - earlier
        scores.append(_NEUTRAL + 0.5 * delta / scale)
    return scores
