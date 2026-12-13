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

1. **Retrieve by meaning.** A search for `SSO` can find both “Atlas uses one identity provider” and “Atlas ships Single Sign-On (SSO).”
2. **Rerank the candidates.** The score combines semantic similarity (70%), keyword relevance (20%), and entity matches (10%). The exact term and linked alias can move the second memory to the top.

We start with vector candidates to find memories phrased differently and to measure what keyword and entity boosts add on a fixed set. Giving meaning 70% of the score keeps paraphrases competitive when an exact word match is incidental. Keyword matches get 20%, and linked names and aliases get 10% because a name match alone can be ambiguous. These are starting weights.

A 50/50 blend gives semantic and keyword scores equal weight. Candidate selection is a separate choice. Running keyword search independently would let exact names and IDs enter the results even when they fall outside the vector candidate window.
