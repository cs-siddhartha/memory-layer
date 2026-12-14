"""Exercise failure recovery and deletion against the live database and HTTP adapter."""

import asyncio
from typing import Any
from uuid import UUID

import httpx2

from evaluation.fixtures import GOAL, RACE_FACT
from evaluation.postgres import Postgres
from evaluation.providers import ReplayProviders


async def ingest(
    client: httpx2.AsyncClient,
    scope: dict[str, str],
    key: str,
    text: str,
    *,
    timestamp: str | None = None,
    assistant: str | None = None,
) -> httpx2.Response:
    """Send an attributed fixture through the same HTTP contract used by harnesses."""
    messages = [{"role": "user", "content": text}]
    if assistant:
        messages.append({"role": "assistant", "content": assistant})
    return await client.post(
        "/v1/ingestions",
        headers={"Idempotency-Key": key},
        json=scope
        | {"harness_id": "evaluation", "messages": messages, "occurred_at": timestamp},
    )


async def _search(
    client: httpx2.AsyncClient, scope: dict[str, str], text: str
) -> list[dict[str, Any]]:
    """Read search results with a cutoff so unrelated fixture vectors stay excluded."""
    response = await client.post(
        "/v1/memories/search",
        json=scope
        | {
            "query": text,
            "min_similarity": 0.4,
        },
    )
    response.raise_for_status()
    return list(response.json())


async def evaluate_recovery(
    client: httpx2.AsyncClient, database: Postgres, provider: ReplayProviders
) -> dict[str, Any]:
    """Verify callers can recover after dependency failures and measure deletion limits."""
    scope = {"owner_id": "evaluation", "scope_id": "recovery"}
    checks: dict[str, bool] = {}
    provider.fail_extraction = True
    try:
        rejected = await ingest(client, scope, "provider", GOAL)
    finally:
        provider.fail_extraction = False
    before = await client.get("/v1/memories", params=scope)
    provider.invalid_embedding = True
    try:
        invalid = await ingest(client, scope, "provider", GOAL)
    finally:
        provider.invalid_embedding = False
    after = await client.get("/v1/memories", params=scope)
    attempts = await asyncio.gather(
        ingest(client, scope, "provider", GOAL),
        ingest(client, scope, "provider", GOAL),
    )
    outcomes = [attempt.raise_for_status().json() for attempt in attempts]
    checks["provider_failures_rollback_and_retry"] = (
        rejected.status_code == invalid.status_code == 503
        and "private fixture" not in rejected.text
        and before.json() == after.json() == []
        and sum(result["created_memories"] or 0 for result in outcomes) == 1
        and sum(result["replayed"] for result in outcomes) == 1
        and len({result["source_event_id"] for result in outcomes}) == 1
    )
    unsupported = await ingest(
        client, scope, "unsupported", "Evidence validation probe."
    )
    checks["ungrounded_extraction_rejected"] = unsupported.status_code == 503

    try:
        await asyncio.to_thread(database.disconnect)
        outage = await client.get("/v1/memories", params=scope)
    finally:
        await asyncio.to_thread(database.reconnect)
    recovery = await client.get("/v1/memories", params=scope)
    checks["database_interruption_recovers"] = (
        outage.status_code == 503 and recovery.status_code == 200
    )
    denied = await client.get(
        "/v1/memories", params=scope | {"scope_id": "outside-grant"}
    )
    checks["scope_isolation"] = denied.status_code == 403

    seeded = await ingest(client, scope, "delete", RACE_FACT)
    seeded.raise_for_status()
    event_id = seeded.json()["source_event_id"]
    memory = (await _search(client, scope, "SQLite local cache"))[0]
    memory_id = UUID(memory["id"])
    resource = f"/v1/memories/{memory_id}"
    await asyncio.to_thread(database.archive, "before")
    deleted = await client.delete(resource, params=scope)
    history = await client.get(f"{resource}/history", params=scope)
    replayed = await ingest(client, scope, "delete", RACE_FACT)
    replayed.raise_for_status()
    checks["deleted_memory_absent_from_search_and_completed_replay"] = (
        deleted.status_code == 204
        and replayed.json()["replayed"]
        and not await _search(client, scope, "SQLite local cache")
    )
    checks["deleted_history_and_entity_links_removed"] = (
        history.status_code == 404
        and await asyncio.to_thread(
            database.sql,
            f"""
            SELECT (SELECT count(*) FROM memory_versions WHERE memory_id = '{memory_id}'),
                   (SELECT count(*) FROM memory_entities WHERE memory_id = '{memory_id}'),
                   (SELECT count(*) FROM memory_operations WHERE memory_id = '{memory_id}')
        """,
        )
        == "0|0|0"
    )
    original = await client.get(f"/v1/source-events/{event_id}", params=scope)
    checks["source_evidence_retained"] = (
        original.status_code == 200
        and original.json()["messages"][0]["content"] == RACE_FACT
    )
    await asyncio.to_thread(database.archive, "after")
    before_db = await asyncio.to_thread(database.restore, "before")
    after_db = await asyncio.to_thread(database.restore, "after")
    snapshot = f"""
        SELECT (SELECT count(*) FROM memories WHERE id = '{memory_id}' AND embedding IS NOT NULL),
               (SELECT count(*) FROM memory_versions WHERE memory_id = '{memory_id}'),
               (SELECT count(*) FROM memory_entities WHERE memory_id = '{memory_id}')
    """
    checks["backups_restore_pre_and_post_delete_state"] = (
        await asyncio.to_thread(database.sql, snapshot, before_db) == "1|1|1"
        and await asyncio.to_thread(database.sql, snapshot, after_db) == "0|0|0"
    )
    race = await _delete_while_ingesting(client, provider, scope)
    pending = await _retry_after_delete(client, provider, scope)
    return {
        "checks": checks,
        "in_flight_delete": race,
        "pending_retry_after_delete": pending,
    }


async def _delete_while_ingesting(
    client: httpx2.AsyncClient,
    provider: ReplayProviders,
    scope: dict[str, str],
) -> dict[str, Any]:
    """Find out if a separately keyed ingestion can recreate a just-deleted fact."""
    created = await ingest(client, scope, "race-seed", RACE_FACT)
    created.raise_for_status()
    previous = (await _search(client, scope, "SQLite local cache"))[0]
    provider.pause_extraction = True
    async with asyncio.TaskGroup() as tasks:
        later = tasks.create_task(ingest(client, scope, "race-in-flight", RACE_FACT))
        try:
            await asyncio.wait_for(provider.entered.wait(), timeout=10)
            deleted = await client.delete(
                f"/v1/memories/{previous['id']}", params=scope
            )
            deleted.raise_for_status()
        finally:
            provider.pause_extraction = False
            provider.resume.set()
    later.result().raise_for_status()
    visible = await _search(client, scope, "SQLite local cache")
    return {
        "original_deleted": all(hit["id"] != previous["id"] for hit in visible),
        "fact_recreated_by_in_flight_source": any(
            hit["content"] == RACE_FACT for hit in visible
        ),
    }


async def _retry_after_delete(
    client: httpx2.AsyncClient,
    provider: ReplayProviders,
    scope: dict[str, str],
) -> dict[str, bool]:
    """Retry a previously staged source after deleting its matching fact."""
    hits = await _search(client, scope, "SQLite local cache")
    if not hits:
        created = await ingest(client, scope, "retry-seed", RACE_FACT)
        created.raise_for_status()
        hits = await _search(client, scope, "SQLite local cache")
    memory_id = hits[0]["id"]
    provider.fail_extraction = True
    try:
        failed = await ingest(client, scope, "retry-pending", RACE_FACT)
    finally:
        provider.fail_extraction = False
    deleted = await client.delete(f"/v1/memories/{memory_id}", params=scope)
    deleted.raise_for_status()
    retry = await ingest(client, scope, "retry-pending", RACE_FACT)
    retry.raise_for_status()
    visible = await _search(client, scope, "SQLite local cache")
    return {
        "staged_retry_exercised": failed.status_code == 503,
        "original_deleted": all(hit["id"] != memory_id for hit in visible),
        "fact_recreated_by_staged_retry": any(
            hit["content"] == RACE_FACT for hit in visible
        ),
    }
