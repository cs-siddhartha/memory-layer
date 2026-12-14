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

## Search

Vector search selects candidates by meaning. The base score combines semantic similarity (70%), keyword relevance (20%), and entity matches (10%). For questions about time, the final score combines the base score (75%) and temporal relevance (25%).

- **Search for `SSO`.** Suppose vector search finds a 2021 decision to use one identity provider and a 2024 rollout of Single Sign-On (SSO). The exact keyword and linked alias can put the rollout first, with an illustrative base score of 0.81 versus 0.67.
- **Search for `SSO` with a 2021 date range.** The same candidates can change order. The 2021 decision gets a temporal score of 1, bringing its final score to 0.75. The 2024 rollout gets a temporal score of 0 and a final score of 0.61. Undated memories remain eligible.

We start with vector candidates to find memories phrased differently and to measure what keyword and entity boosts add on a fixed set. Giving meaning 70% of the score keeps paraphrases competitive when an exact word match is incidental. Keyword matches get 20%, and linked names and aliases get 10% because a name match alone can be ambiguous. These are starting weights.

A 50/50 blend gives semantic and keyword scores equal weight. Candidate selection is a separate choice. Running keyword search independently would let exact names and IDs enter the results even when they fall outside the vector candidate window.

## Evaluation

Run `uv run python -m evaluation.run` with Docker to check retrieval quality and recovery against a disposable database. See the [baseline results and deletion limits](evaluation/README.md).

## Cloudflare Python Workers

The Worker serves `/v1` and `/mcp` using PostgreSQL with pgvector through Hyperdrive. Install Node.js for `npx`, which Pywrangler uses to run Wrangler. Apply migrations with `uv run alembic upgrade head` from the repository root.

**Run locally.** Set `CLOUDFLARE_HYPERDRIVE_LOCAL_CONNECTION_STRING_HYPERDRIVE` to a plain `postgresql://` URL. Put the client grants, provider keys, and any optional provider settings from [`.env.example`](.env.example) in `.dev.vars`. [Hyperdrive local development](https://developers.cloudflare.com/hyperdrive/configuration/local-development/)

```sh
uv sync --locked
uv run pywrangler dev
```

**Deploy.** Create a Hyperdrive configuration with query caching disabled and set its ID in [`wrangler.jsonc`](wrangler.jsonc). Sign in with `npx wrangler login`, then run `uv run pywrangler deploy`. Upload the client grants and provider keys with `npx wrangler secret put NAME`. Set `MEMORY_LAYER_MCP_ALLOWED_HOSTS` to a JSON array containing your public Worker hostname. Check `/health`, then verify an authenticated write and search. [Hyperdrive setup](https://developers.cloudflare.com/hyperdrive/get-started/) · [Worker secrets](https://developers.cloudflare.com/workers/configuration/secrets/)
