"""Run with uv run python -m evaluation.run from the repository root."""

import argparse
import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from math import ceil, isfinite
from statistics import mean, median
from time import perf_counter
from typing import Any
from uuid import uuid4

import httpx2
from pydantic import AnyHttpUrl, SecretStr

from evaluation.fixtures import QUERIES, SOURCES, TEMPORAL_GOLD
from evaluation.postgres import Postgres, disposable_postgres
from evaluation.providers import ReplayProviders, Usage
from evaluation.recovery import evaluate_recovery, ingest
from main.application import create_app
from main.config import ApiClientGrant, Settings
from main.memories import MemoryRead, MemorySearchHit, normalize_memory_text
from main.source_events import SourceEventRead

_RATES = (0.40, 1.60, 0.02)


@asynccontextmanager
async def api_client(
    settings: Settings,
    usage: Usage,
    replay: ReplayProviders | None = None,
) -> AsyncIterator[httpx2.AsyncClient]:
    """Exercise the real application using a database and credentials owned by the runner."""
    app = create_app(settings)
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(app.router.lifespan_context(app))
        if replay is not None:
            app.state.extraction_client = await stack.enter_async_context(
                httpx2.AsyncClient(
                    base_url="https://fixture.invalid/v1/",
                    transport=httpx2.MockTransport(replay.extract),
                )
            )
            app.state.embedding_client = await stack.enter_async_context(
                httpx2.AsyncClient(transport=httpx2.MockTransport(replay.embed))
            )
        app.state.extraction_client.event_hooks["response"].append(
            partial(usage.record, "extraction")
        )
        app.state.embedding_client.event_hooks["response"].append(
            partial(usage.record, "embedding")
        )
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url="http://localhost",
            headers={
                "Authorization": f"Bearer {settings.api_clients[0].token.get_secret_value()}"
            },
        ) as client:
            yield client


def latency(samples: list[float]) -> dict[str, float | int]:
    """Report median and nearest-rank p95 for elapsed HTTP time in milliseconds."""
    ordered = sorted(samples)
    return {
        "requests": len(samples),
        "p50_ms": round(median(ordered) * 1_000, 2),
        "p95_ms": round(ordered[ceil(0.95 * len(ordered)) - 1] * 1_000, 2),
    }


async def quality(
    client: httpx2.AsyncClient,
    scope_id: str,
    query_runs: int,
) -> dict[str, Any]:
    """Measure extraction, temporal metadata, and search against human-labeled fixtures."""
    scope = {"owner_id": "evaluation", "scope_id": scope_id}
    actual: dict[str, MemoryRead] = {}
    evidence: dict[str, SourceEventRead] = {}
    extraction: list[dict[str, Any]] = []
    ingestion_times: list[float] = []
    provenance_correct = provenance_checks = 0
    for case in SOURCES:
        start = perf_counter()
        response = await ingest(
            client,
            scope,
            case.name,
            case.text,
            timestamp=case.timestamp,
            assistant=case.assistant,
        )
        ingestion_times.append(perf_counter() - start)
        memories: list[MemoryRead] = []
        if response.is_success:
            event_id = response.json()["source_event_id"]
            source = (
                await client.get(f"/v1/source-events/{event_id}", params=scope)
            ).raise_for_status()
            event = SourceEventRead.model_validate(source.json())
            evidence[event_id] = event
            expected_messages = [("user", case.text)]
            if case.assistant:
                expected_messages.append(("assistant", case.assistant))
            provenance_checks += 1
            provenance_correct += (
                event.owner_id,
                event.scope_id,
                event.harness_id,
            ) == ("evaluation", scope_id, "evaluation") and [
                (message.role, message.content) for message in event.messages
            ] == expected_messages
            records = (
                await client.get(
                    "/v1/memories", params=scope | {"source_event_id": event_id}
                )
            ).raise_for_status()
            memories = [MemoryRead.model_validate(record) for record in records.json()]
        gold = set(case.gold)
        observed = {normalize_memory_text(memory.content) for memory in memories}
        extraction.append(
            {
                "case": case.name,
                "status": response.status_code,
                "true_positives": len(gold & observed),
                "false_positives": sorted(observed - gold),
                "false_negatives": sorted(gold - observed),
            }
        )
        for memory in memories:
            primary = evidence.get(str(memory.source_event_id))
            provenance_checks += 1
            provenance_correct += bool(
                primary
                and any(
                    message.role == "user" and memory.content in message.content
                    for message in primary.messages
                )
            )
            actual.setdefault(memory.content, memory)

    temporal_errors = []
    for content, day, precision, approximate in TEMPORAL_GOLD:
        captured = actual.get(content)
        date = captured.temporal.start if captured and captured.temporal else None
        date_fields = (
            (date.earliest.isoformat(), date.precision, date.approximate)
            if date
            else (None, None, None)
        )
        if captured is None or date_fields != (day, precision, approximate):
            temporal_errors.append(
                {
                    "fact": content,
                    "expected": [day, precision, approximate],
                    "actual": date_fields,
                }
            )
    n_true = sum(case["true_positives"] for case in extraction)
    n_predicted = n_true + sum(len(case["false_positives"]) for case in extraction)
    n_relevant = n_true + sum(len(case["false_negatives"]) for case in extraction)
    return {
        "extraction": {
            "precision": n_true / n_predicted if n_predicted else None,
            "recall": n_true / n_relevant,
            "confirmed_facts": n_true,
            "cases": extraction,
        },
        "provenance": {"correct": provenance_correct, "checks": provenance_checks},
        "temporal": {"errors": temporal_errors, "checks": len(TEMPORAL_GOLD)},
        "ingestion_latency": latency(ingestion_times),
        "search": {
            mode: await search_quality(client, scope, mode, query_runs)
            for mode in ("semantic", "combined")
        },
    }


async def search_quality(
    client: httpx2.AsyncClient,
    scope: dict[str, str],
    mode: str,
    query_runs: int,
) -> dict[str, Any]:
    """Report recall@3, MRR, first-hit accuracy for time queries, and unknown-answer misses."""
    samples: list[float] = []
    queries = []
    recalls = []
    reciprocal_ranks = []
    temporal_correct = temporal_queries = unknown_false_positives = 0
    preferred_correct = preferred_queries = failed_requests = 0
    for query in QUERIES:
        results: list[MemorySearchHit] = []
        for repetition in range(query_runs):
            start = perf_counter()
            response = await client.post(
                "/v1/memories/search",
                json=scope
                | {
                    "query": query.text,
                    "ranking": mode,
                    "limit": 3,
                    "min_similarity": 0.4,
                },
            )
            samples.append(perf_counter() - start)
            failed_requests += not response.is_success
            if repetition == 0 and response.is_success:
                results = [
                    MemorySearchHit.model_validate(record) for record in response.json()
                ]
        names = [normalize_memory_text(hit.content) for hit in results]
        matching = [
            index for index, text in enumerate(names, 1) if text in query.relevant
        ]
        if query.relevant:
            recalls.append(len(set(names) & set(query.relevant)) / len(query.relevant))
            reciprocal_ranks.append(1 / matching[0] if matching else 0)
        else:
            unknown_false_positives += bool(names)
        if query.first is not None:
            preferred_queries += 1
            preferred_correct += bool(names and names[0] == query.first)
        if query.temporal:
            temporal_queries += 1
            temporal_correct += bool(names and names[0] == query.first)
        queries.append(
            {
                "query": query.text,
                "results": names,
                "gold": query.relevant,
                "status": response.status_code,
            }
        )
    return {
        "recall_at_3": mean(recalls),
        "mrr_at_3": mean(reciprocal_ranks),
        "preferred_first_hit": {
            "correct": preferred_correct,
            "queries": preferred_queries,
        },
        "temporal_first_hit": {
            "correct": temporal_correct,
            "queries": temporal_queries,
        },
        "unknown_queries_with_results": unknown_false_positives,
        "failed_requests": failed_requests,
        "latency": latency(samples),
        "queries": queries,
    }


async def evaluate(
    database: Postgres,
    live: Settings | None,
    query_runs: int,
    rates: tuple[float, float, float],
) -> dict[str, Any]:
    """Use synthetic provider responses for recovery and optionally compare the live models."""
    usage = Usage()
    grant = ApiClientGrant(
        token=SecretStr(uuid4().hex),
        owner_id="evaluation",
        scope_ids=frozenset({"quality", "live", "recovery"}),
    )
    settings = Settings.model_construct(
        database_url=SecretStr(database.url()),
        api_clients=(grant,),
        embedding_api_key=None,
        extraction_api_key=None,
        extraction_base_url=AnyHttpUrl("https://fixture.invalid/v1/"),
        extraction_model="fixture-extraction",
    )
    replay = ReplayProviders()
    async with api_client(settings, usage, replay) as client:
        report = await quality(client, "quality", query_runs)
    report["usage"] = usage.report(_RATES)
    async with api_client(settings, Usage(), replay) as client:
        recovery = await evaluate_recovery(client, database, replay)
    result = {"replay": report, "recovery": recovery}
    if live is not None:
        usage = Usage()
        settings = live.model_copy(
            update={
                "database_url": SecretStr(database.url()),
                "api_clients": (grant,),
            }
        )
        async with api_client(settings, usage) as client:
            result["live"] = await quality(client, "live", query_runs)
        result["live"]["usage"] = usage.report(rates)
    return result


def main() -> None:
    """Print a JSON report and fail the command when a recovery invariant fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also run synthetic inputs against configured model providers.",
    )
    parser.add_argument("--query-runs", type=int, default=3)
    parser.add_argument(
        "--strict-delete",
        action="store_true",
        help="Exit with an error if in-flight or previously staged sources recreate a deleted fact.",
    )
    parser.add_argument(
        "--rates",
        type=float,
        nargs=3,
        metavar=("EXTRACTION_INPUT", "EXTRACTION_OUTPUT", "EMBEDDING_INPUT"),
        help="Live prices in USD per million tokens, in the order shown.",
    )
    args = parser.parse_args()
    if args.query_runs < 1:
        parser.error("--query-runs must be positive")
    configured = None
    rates = _RATES
    if args.live:
        configured = Settings()
        if (
            configured.embedding_api_key is None
            or configured.extraction_api_key is None
        ):
            parser.error("--live requires configured extraction and embedding API keys")
        if args.rates is None or any(
            not isfinite(rate) or rate < 0 for rate in args.rates
        ):
            parser.error("--live requires three finite nonnegative --rates values")
        rates = (args.rates[0], args.rates[1], args.rates[2])
    with disposable_postgres() as database:
        result = asyncio.run(evaluate(database, configured, args.query_runs, rates))
    print(json.dumps(result, indent=2))
    recovery = result["recovery"]
    active = recovery["in_flight_delete"]
    pending = recovery["pending_retry_after_delete"]
    if (
        not all(recovery["checks"].values())
        or not active["original_deleted"]
        or not pending["original_deleted"]
        or not pending["staged_retry_exercised"]
        or (
            args.strict_delete
            and (
                active["fact_recreated_by_in_flight_source"]
                or pending["fact_recreated_by_staged_retry"]
            )
        )
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
