"""Keep extracted entity labels grounded in the fact that mentions them."""

import re
from collections.abc import Sequence
from typing import Literal
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field

_MAX_LABEL_CHARS = 120


class EntityMention(BaseModel):
    """Group a name and its supported aliases within a single fact."""

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    kind: Literal["person", "organization", "project", "product", "place", "other"]
    aliases: list[str] = Field(max_length=4)


def normalize_label(text: str) -> str:
    """Normalize Unicode composition and whitespace while preserving identity spelling."""
    return " ".join(normalize("NFC", text).split())


def label_pattern(label: str) -> str:
    return rf"(?<!\w){re.escape(label)}(?!\w)"


def ground_entities(
    fact: str, proposed: Sequence[EntityMention]
) -> list[EntityMention]:
    """Keep literal names and aliases supported by an explicit marker or acronym."""
    text = normalize_label(fact)
    mentions: dict[tuple[str, str, tuple[str, ...]], EntityMention] = {}
    for entity in proposed:
        name = normalize_label(entity.name)
        if not 0 < len(name) <= _MAX_LABEL_CHARS or not re.search(
            label_pattern(name), text
        ):
            continue
        aliases = set()
        for value in entity.aliases:
            alias = normalize_label(value)
            if (
                0 < len(alias) <= _MAX_LABEL_CHARS
                and alias != name
                and _is_supported_alias(text, name, alias)
            ):
                aliases.add(alias)
        ordered = sorted(aliases)
        mentions.setdefault(
            (name, entity.kind, tuple(ordered)),
            EntityMention(name=name, kind=entity.kind, aliases=ordered),
        )
    return list(mentions.values())


def _is_supported_alias(text: str, name: str, alias: str) -> bool:
    """Avoid inferring equivalence from names that merely appear in the same fact."""
    prefix = label_pattern(name)
    label = label_pattern(alias)
    marker = r"(?i:aka|also called|also known as)"
    explicit = rf"{prefix}(?: \({marker} {label}\)| {marker} {label})"
    if re.search(explicit, text):
        return True
    initials = "".join(word[0] for word in re.findall(r"[^\W_]+", name)).upper()
    return (
        len(initials) > 1
        and initials == alias
        and re.search(rf"{prefix} \({label}\)", text) is not None
    )
