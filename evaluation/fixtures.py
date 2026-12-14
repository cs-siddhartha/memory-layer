"""A small labeled corpus and provider responses for reproducible replay."""

from dataclasses import dataclass
from typing import Any

PREFERENCE = "I prefer tea in the morning."
OLD_JOB = "I used to work at Harbor from 2020 to 2022."
NEW_JOB = "I currently work at Atlas since May 2024."
SSO = "Atlas shipped Single Sign-On (SSO) yesterday."
PARAPHRASE = "Atlas rolled out its SSO feature on January 1, 2025."
LOGIN = "Atlas uses one identity provider for login."
GOAL = "My goal is to make Atlas usable offline."
RELATION = "Alex maintains Atlas."
EXACT_ID = "AUTH-217 is the manual access review ticket."
APPROXIMATE = "Atlas launched its preview around 2021."
UNKNOWN_DATE = "I deployed Atlas yesterday."
RACE_FACT = "Atlas chose SQLite for its local cache."


@dataclass(frozen=True)
class SourceCase:
    """Give each source a separate gold result and optional local timestamp."""

    name: str
    text: str
    gold: tuple[str, ...]
    timestamp: str | None = None
    assistant: str | None = None


SOURCES = (
    SourceCase("preference", PREFERENCE, (PREFERENCE,)),
    SourceCase("former", OLD_JOB, (OLD_JOB,), "2025-06-07T13:00:00Z"),
    SourceCase("current", NEW_JOB, (NEW_JOB,), "2025-01-23T14:00:00Z"),
    SourceCase("sso", SSO, (SSO,), "2025-01-02T00:15:00+14:00"),
    SourceCase("duplicate", SSO, (SSO,), "2025-01-02T00:15:00+14:00"),
    SourceCase("paraphrase", PARAPHRASE, (), "2025-01-03T00:00:00Z"),
    SourceCase("login", LOGIN, (LOGIN,)),
    SourceCase("goal", GOAL, (GOAL,)),
    SourceCase("relationship", RELATION, (RELATION,)),
    SourceCase("exact-id", EXACT_ID, (EXACT_ID,)),
    SourceCase("late-capture", APPROXIMATE, (APPROXIMATE,), "2025-09-01T00:00:00Z"),
    SourceCase("unknown-date", UNKNOWN_DATE, (UNKNOWN_DATE,)),
    SourceCase("quotation", 'Pat said, "I prefer coffee in the morning."', ()),
    SourceCase(
        "suggestion", "What should I drink?", (), assistant="Try drinking coffee."
    ),
)


@dataclass(frozen=True)
class QueryCase:
    """Label relevant results and a preferred first result when time disambiguates."""

    text: str
    relevant: tuple[str, ...]
    first: str | None = None
    temporal: bool = False


QUERIES = (
    QueryCase("What drink do I prefer?", (PREFERENCE,)),
    QueryCase("SSO", (SSO, LOGIN), SSO),
    QueryCase("Where do I currently work?", (NEW_JOB,), NEW_JOB, temporal=True),
    QueryCase("Where did I work in 2021?", (OLD_JOB,), OLD_JOB, temporal=True),
    QueryCase("AUTH-217", (EXACT_ID,)),
    QueryCase("Which pet do I own?", ()),
)

TEMPORAL_GOLD = (
    (SSO, "2025-01-01", "day", False),
    (APPROXIMATE, "2021-01-01", "year", True),
    (UNKNOWN_DATE, None, None, None),
)


def replay_fact(text: str, index: int) -> dict[str, Any] | None:
    """Replay a preselected provider answer, including grounded temporal spans."""
    accepted = {
        PREFERENCE,
        OLD_JOB,
        NEW_JOB,
        SSO,
        LOGIN,
        GOAL,
        RELATION,
        EXACT_ID,
        APPROXIMATE,
        UNKNOWN_DATE,
        RACE_FACT,
    }
    if text not in accepted:
        return None
    dates = {
        OLD_JOB: ("state", "completed", "used to work", "2020", "2022"),
        NEW_JOB: ("state", "ongoing", "currently work", "May 2024", None),
        SSO: ("event", "completed", "shipped", "yesterday", None),
        APPROXIMATE: ("event", "completed", "launched", "around 2021", None),
        UNKNOWN_DATE: ("event", "completed", "deployed", "yesterday", None),
    }
    temporal = (
        dict(
            zip(
                ("kind", "status", "status_quote", "start_quote", "end_quote"),
                dates[text],
                strict=True,
            )
        )
        if text in dates
        else None
    )
    entities = []
    if text == SSO:
        entities.append(
            {"name": "Single Sign-On", "kind": "product", "aliases": ["SSO"]}
        )
    if text == RACE_FACT:
        entities.append({"name": "SQLite", "kind": "product", "aliases": []})
    return {
        "message_index": index,
        "quote": text,
        "temporal": temporal,
        "entities": entities,
    }
