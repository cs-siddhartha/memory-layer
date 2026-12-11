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
