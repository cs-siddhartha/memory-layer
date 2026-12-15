# End-to-end evaluation

Run from the repository root with Docker running.

```sh
uv run python -m evaluation.run > evaluation.json
```

The default run starts a disposable PostgreSQL and pgvector container, applies migrations, and uses synthetic provider responses. The report includes labeled outcomes for each source and query. Use `--strict-delete` to fail on either deletion race described below.

To measure live providers, configure both API keys and run with `--live --rates INPUT OUTPUT EMBEDDING`. Supply the three prices in USD per million tokens. The runner sends the synthetic evaluation corpus to the configured providers. Cost estimates use their reported usage and the supplied rates.

## Replay baseline

| Measure | Semantic | Combined |
|---|---:|---:|
| Recall@3 | 0.80 | 0.80 |
| Mean reciprocal rank@3 | 0.70 | 0.80 |
| Correct first hit on time queries | 1 of 2 | 2 of 2 |
| Search latency p50 / p95 | 3.36 / 4.49 ms | 3.46 / 9.65 ms |

Across 14 source cases, all 11 expected fact links were present with no extra facts. All 25 provenance checks and three temporal metadata checks passed. Ingestion latency was 13.41 ms at p50 and 70.03 ms at p95. The replay supplied 1,680 extraction input tokens, 490 extraction output tokens, and 302 embedding input tokens. The illustrative list-price estimate is $0.00146. These figures describe one local replay with mocked providers. [OpenAI extraction pricing](https://developers.openai.com/api/docs/models/gpt-4.1-mini) · [Embedding pricing](https://developers.openai.com/api/docs/models/text-embedding-3-small)

## Recovery and deletion

- The service recovered from an extraction failure, an invalid embedding batch, and rejected PostgreSQL connections. Concurrent retries completed the original keyed ingestion once.
- Deleting a memory removed it from search and removed its history, entity links, and operations. Replaying the completed ingestion key left it deleted.
- A different source already in flight could recreate the same fact under a new ID after deletion. A staged source that failed before deletion could also recreate it on retry. Both cases reproduce with `--strict-delete`. Define the expected scope of deletion and enforce it against pending writes in a separate increment.
- PostgreSQL restored the original memory, vector, revision, and entity link from a backup taken before deletion. A backup taken afterward restored their absence. The original source message remains available after a memory deletion. Deployments need to set their own expiry for older archives and account for retained sources separately. [PostgreSQL logical backups](https://www.postgresql.org/docs/current/app-pgdump.html)

## Independent keyword retrieval

The same replay after adding keyword candidates returned the exact `AUTH-217` memory first. Combined Recall@3 and mean reciprocal rank@3 reached **1.00**, up from **0.80** on both measures in the baseline above. Vector-only Recall@3 stayed at **0.80**. Run the suite with live provider credentials to measure model quality and provider latency separately from replay.
