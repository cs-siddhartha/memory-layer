# Code architecture

The tree starts at `src/main/` and groups its modules by responsibility. Uvicorn starts at `main/__init__.py`. Cloudflare Workers start at `src/worker.py`. Both use `create_app` in `application.py`.

```mermaid
flowchart LR
    root["main (src/main)"]

    root --> runtime["App and transports"]
    runtime --> entry["__init__.py · Uvicorn entry"]
    runtime --> app["application.py · app setup"]
    runtime --> config["config.py · settings"]
    runtime --> api["api.py · REST"]
    runtime --> mcp["mcp_adapter.py · MCP tools"]
    runtime --> auth["auth.py · tokens and scope grants"]

    root --> service["service.py · shared memory operations"]
    service --> ingestion["ingestion.py · retry and deduplication"]
    ingestion --> extraction["extraction.py · evidence-backed facts"]
    extraction --> entities["entities.py · names and aliases"]
    extraction --> temporal["temporal.py · date evidence"]
    service --> sources["source_events.py · original messages"]
    service --> memories["memories.py · writes, history, and search"]
    memories --> ranking["temporal_search.py · time intent and scoring"]
    service --> embedding["embeddings.py · model vectors"]
    service --> errors["service_errors.py · shared error responses"]

    root --> storage["Storage"]
    storage --> models["models.py · PostgreSQL tables"]
    storage --> database["database.py · session contract and native sessions"]
    storage --> workerdb["worker_database.py · Worker sessions"]
```

`migrations/` contains the Alembic schema changes. `evaluation/` measures quality and recovery. `examples/shared_memory.py` shows an HTTP writer and an MCP reader sharing memories.

See the [user flow](user-flow.md) for how these modules handle a write and a search.
