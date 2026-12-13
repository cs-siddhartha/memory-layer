"""Ground temporal metadata in quoted dates and the source's local calendar."""

import re
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict

_DAY = timedelta(days=1)
_MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
_MONTH_NUMBERS = {
    label: number
    for number, name in enumerate(_MONTHS, 1)
    for label in (name, name[:3])
}
_MONTH = "(?:" + "|".join(f"{name}|{name[:3]}" for name in _MONTHS) + ")"
DATE_EXPRESSION = (
    rf"(?:\d{{4}}(?:-\d{{2}}(?:-\d{{2}})?)?|{_MONTH}(?: \d{{1,2}},?)? \d{{4}}"
    r"|today|yesterday|tomorrow|(?:last|this|next) (?:week|month|year)"
    r"|\d{1,4} (?:days?|weeks?) ago)"
)
TemporalStatus = Literal["ongoing", "completed", "unknown"]
TemporalKind = Literal["event", "state", "unknown"]


class DateWindow(BaseModel):
    """Represent a date at its stated precision with an exclusive upper bound."""

    model_config = ConfigDict(frozen=True)

    earliest: date
    before: date
    precision: Literal["day", "week", "month", "year"]
    approximate: bool = False


TemporalIdentity = tuple[
    TemporalKind, TemporalStatus, DateWindow | None, DateWindow | None, date | None
]


class TemporalDetails(BaseModel):
    """Describe the fact's own timeline and the day on which it was reported."""

    kind: TemporalKind
    status: TemporalStatus
    start: DateWindow | None = None
    end: DateWindow | None = None
    observed_on: date | None = None

    def identity(self) -> TemporalIdentity:
        """Separate repeated wording about different events or ongoing observations."""
        observed = self.observed_on if self.status == "ongoing" else None
        return self.kind, self.status, self.start, self.end, observed


class TemporalEvidence(BaseModel):
    """Ask the provider for evidence spans while keeping date interpretation local."""

    model_config = ConfigDict(extra="forbid", strict=True)

    kind: TemporalKind
    status: TemporalStatus
    status_quote: str | None
    start_quote: str | None
    end_quote: str | None


def parse_date_window(value: str, anchor: date | None) -> DateWindow | None:
    """Parse supported English and ISO expressions without inventing missing dates."""
    phrase = " ".join(value.lower().split())
    qualifier = re.match(r"(?:around|about|approximately|circa|roughly) ", phrase)
    if qualifier:
        phrase = phrase[qualifier.end() :]
    try:
        window = _parse_date(phrase, anchor)
    except (ValueError, OverflowError):
        return None
    if window is not None and qualifier:
        return window.model_copy(update={"approximate": True})
    return window


def _parse_date(phrase: str, anchor: date | None) -> DateWindow | None:
    """Resolve absolute dates directly and relative dates against a supplied anchor."""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", phrase):
        return _day_window(date.fromisoformat(phrase))
    if re.fullmatch(r"\d{4}-\d{2}", phrase):
        year, month = map(int, phrase.split("-"))
        return _month_window(year, month)
    if re.fullmatch(r"\d{4}", phrase):
        return _year_window(int(phrase))
    named = re.fullmatch(rf"({_MONTH})(?: (\d{{1,2}}),?)? (\d{{4}})", phrase)
    if named:
        month_name, day, year_text = named.groups()
        month = _MONTH_NUMBERS[month_name]
        year = int(year_text)
        return (
            _day_window(date(year, month, int(day)))
            if day
            else _month_window(year, month)
        )
    if anchor is None:
        return None

    offsets = {"yesterday": -1, "today": 0, "tomorrow": 1}
    if phrase in offsets:
        return _day_window(anchor + offsets[phrase] * _DAY)
    ago = re.fullmatch(r"(\d{1,4}) (day|week)s? ago", phrase)
    if ago:
        count, unit = ago.groups()
        return _day_window(anchor - int(count) * (7 if unit == "week" else 1) * _DAY)
    relative = re.fullmatch(r"(last|this|next) (week|month|year)", phrase)
    if relative:
        when, unit = relative.groups()
        offset = {"last": -1, "this": 0, "next": 1}[when]
        if unit == "year":
            return _year_window(anchor.year + offset)
        if unit == "month":
            year, month = divmod(anchor.year * 12 + anchor.month - 1 + offset, 12)
            return _month_window(year, month + 1)
        monday = anchor + (offset * 7 - anchor.weekday()) * _DAY
        return DateWindow(earliest=monday, before=monday + 7 * _DAY, precision="week")
    return None


def _day_window(day: date) -> DateWindow:
    return DateWindow(earliest=day, before=day + _DAY, precision="day")


def _month_window(year: int, month: int) -> DateWindow:
    start = date(year, month, 1)
    next_year, next_month = divmod(year * 12 + month, 12)
    return DateWindow(
        earliest=start, before=date(next_year, next_month + 1, 1), precision="month"
    )


def _year_window(year: int) -> DateWindow:
    return DateWindow(
        earliest=date(year, 1, 1), before=date(year + 1, 1, 1), precision="year"
    )


def ground_temporal(
    fact: str, proposed: TemporalEvidence | None, observed_on: date | None
) -> TemporalDetails | None:
    """Accept only temporal spans from the fact and leave unsupported dates unknown."""
    if proposed is None:
        return None
    start = _supported_date(proposed.start_quote, fact, observed_on)
    end = _supported_date(proposed.end_quote, fact, observed_on)
    if start is not None and end is not None and end.before <= start.earliest:
        start = end = None
    has_status = bool(
        proposed.status_quote
        and proposed.status_quote.strip()
        and proposed.status_quote in fact
    )
    if not has_status and start is None and end is None:
        return None
    return TemporalDetails(
        kind=proposed.kind,
        status=proposed.status if has_status else "unknown",
        start=start,
        end=end,
        observed_on=observed_on,
    )


def _supported_date(
    span: str | None, fact: str, anchor: date | None
) -> DateWindow | None:
    """Reject invented dates and numeric fragments borrowed from longer tokens."""
    if not span or not span.strip():
        return None
    match = re.search(
        rf"(?<![\w/-])(?:(?i:around|about|approximately|circa|roughly) )?"
        rf"{re.escape(span.strip())}(?![\w/-])",
        fact,
    )
    return parse_date_window(match[0], anchor) if match else None
