# Memory Layer

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the repository root:

```sh
uv sync --locked
uv run uvicorn main:app --reload
```

Check the running service from another terminal:

```sh
curl http://127.0.0.1:8000/health
```

For memory operations, set `MEMORY_LAYER_DATABASE_URL` to PostgreSQL with pgvector, then run `uv run alembic upgrade head`.

## Search

pgvector retrieves semantic candidates and BM25S retrieves keyword candidates from the authorized scope. Memory Layer merges them by ID and reranks them using semantic similarity (70%), BM25 relevance (20%), and entity matches (10%). For questions about time, the final score combines the base score (75%) and temporal relevance (25%).

Each process or Worker isolate caches the BM25S index for recently searched scopes. Adding, correcting, or deleting a fact changes that scope's revision. The next keyword search refreshes the index and later searches reuse it.

- **Search for `SSO`.** Suppose vector search finds a 2021 decision to use one identity provider, and keyword search finds a 2024 rollout of Single Sign-On (SSO). The exact keyword and linked alias can put the rollout first, with an illustrative base score of 0.81 versus 0.67.
- **Search for `SSO` with a 2021 date range.** The same candidates can change order. The 2021 decision gets a temporal score of 1, bringing its final score to 0.75. The 2024 rollout gets a temporal score of 0 and a final score of 0.61. Undated memories remain eligible.

For a ticket ID query such as `AUTH-217`, an exact ID match ranks above other candidates. Set `"ranking": "semantic"` for vector-only search. The `min_similarity` cutoff applies to vector retrieval.

## Evaluation

Run `uv run python -m evaluation.run` with Docker to check retrieval quality and recovery against a disposable database. See the [baseline results and deletion limits](evaluation/README.md).

## Cloudflare Python Workers

```sh
npx wrangler login
npx wrangler hyperdrive create memory-layer --connection-string "${POSTGRES_URL:?Set POSTGRES_URL}" --caching-disabled
${EDITOR:-vi} wrangler.jsonc
MEMORY_LAYER_DATABASE_URL="postgresql+psycopg://${POSTGRES_URL#postgresql://}" uv run --locked alembic upgrade head
uv run --locked pywrangler deploy
npx wrangler secret put MEMORY_LAYER_API_CLIENTS
npx wrangler secret put MEMORY_LAYER_EMBEDDING_API_KEY
curl -fsS "https://${WORKER_HOST:?Set WORKER_HOST}/health"
```
