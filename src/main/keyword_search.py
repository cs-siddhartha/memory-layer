"""Retrieve keyword candidates from reusable BM25S indexes scoped to a corpus revision."""

from collections import OrderedDict
from dataclasses import dataclass
from heapq import nlargest
from re import Pattern
from typing import cast
from uuid import UUID

import bm25s  # type: ignore[import-untyped]
from numpy import flatnonzero
from sqlalchemy import and_, select

from main.database import MemorySession
from main.models import KeywordRevision, Memory

_CACHED_SCOPES = 8


@dataclass(frozen=True, slots=True)
class _KeywordIndex:
    """Keep BM25S document positions aligned with the indexed facts."""

    revision: UUID
    documents: tuple[tuple[UUID, str], ...]
    ranker: bm25s.BM25 | None


_indexes: OrderedDict[tuple[str, str], _KeywordIndex] = OrderedDict()


def _tokenize(texts: list[str]) -> list[list[str]]:
    """Analyze documents and queries consistently, keeping empty rows aligned."""
    tokens = cast(
        list[list[str]],
        bm25s.tokenize(
            texts,
            stopwords="english_plus",
            return_ids=False,
            show_progress=False,
            allow_empty=False,
        ),
    )
    return [[token for token in document if token] for document in tokens]


async def _scope_index(
    session: MemorySession, owner_id: str, scope_id: str
) -> _KeywordIndex | None:
    """Check a small revision row and load the corpus only on a cache miss."""
    key = (owner_id, scope_id)
    scope = (KeywordRevision.owner_id == owner_id, KeywordRevision.scope_id == scope_id)
    revision = await session.scalar(select(KeywordRevision.revision).where(*scope))
    if revision is None:
        return None
    cached = _indexes.get(key)
    if cached is not None and cached.revision == revision:
        _indexes.move_to_end(key)
        return cached

    # Read the revision and its documents in the same snapshot before caching either.
    rows = (
        await session.execute(
            select(KeywordRevision.revision, Memory.id, Memory.content)
            .select_from(KeywordRevision)
            .outerjoin(
                Memory,
                and_(
                    Memory.owner_id == KeywordRevision.owner_id,
                    Memory.scope_id == KeywordRevision.scope_id,
                ),
            )
            .where(*scope)
            .order_by(Memory.id)
        )
    ).all()
    if not rows:
        return None
    revision = rows[0][0]
    cached = _indexes.get(key)
    if cached is not None and cached.revision == revision:
        _indexes.move_to_end(key)
        return cached

    documents = tuple((id_, content) for _, id_, content in rows if id_ is not None)
    tokens = _tokenize([content for _, content in documents])
    ranker = None
    if any(tokens):
        ranker = bm25s.BM25()
        ranker.index(tokens, show_progress=False)
    index = _KeywordIndex(revision, documents, ranker)
    _indexes[key] = index
    _indexes.move_to_end(key)
    if len(_indexes) > _CACHED_SCOPES:
        _indexes.popitem(last=False)
    return index


async def keyword_candidates(
    session: MemorySession,
    owner_id: str,
    scope_id: str,
    query: str,
    limit: int,
    *,
    allowed_ids: set[UUID] | None,
    exact_id: Pattern[str] | None,
) -> dict[UUID, float]:
    """Rank matching documents and select bounded candidates within any search filters."""
    terms = _tokenize([query])[0]
    if not terms or (allowed_ids is not None and not allowed_ids):
        return {}
    index = await _scope_index(session, owner_id, scope_id)
    if index is None or index.ranker is None:
        return {}

    scores = index.ranker.get_scores(terms)
    scored = (
        (index.documents[position], float(scores[position]))
        for position in flatnonzero(scores > 0)
    )
    top = nlargest(
        limit,
        (
            (bool(exact_id and exact_id.search(content)), score, key)
            for (key, content), score in scored
            if allowed_ids is None or key in allowed_ids
        ),
    )
    return {key: score for _, score, key in top}
