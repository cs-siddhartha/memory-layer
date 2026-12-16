# User flow

A coding assistant records “Atlas chose SQLite for its offline cache.” Later, a chat app searches for that decision using its own bearer token with access to the same owner and scope.

```mermaid
sequenceDiagram
    actor User
    participant Writer as Coding assistant
    participant Reader as Chat app
    participant API as REST or MCP
    participant Service as Memory service
    participant Models as Model providers
    participant DB as PostgreSQL and pgvector
    participant Keywords as BM25S

    User->>Writer: Record the SQLite decision
    Writer->>API: Submit messages and an idempotency key
    API->>Service: Authenticate the caller and pass the request
    Service->>Service: Check owner and scope access
    Service->>DB: Save original messages as a source event
    alt Source already processed
        Service-->>API: Return the existing source ID
    else Source needs processing
        Service->>Models: Embed the user messages
        Service->>DB: Look up related memories in the scope
        Service->>Models: Extract facts using the source and related memories
        Service->>Models: Embed the extracted facts
        Service->>DB: Save distinct facts or link repeat evidence, then mark complete
        Service-->>API: Return source ID and outcome
    end
    API-->>Writer: Return the ingestion result

    User->>Reader: What did Atlas choose for its offline cache?
    Reader->>API: Search the shared scope
    API->>Service: Authenticate the caller and pass the query
    Service->>Service: Check owner and scope access
    Service->>Models: Embed the query
    Service->>DB: Read the keyword revision and retrieve scoped vector candidates
    opt Keyword index is missing or stale
        Service->>DB: Load current text for the scope
        Service->>Keywords: Build the index for this revision
    end
    Service->>Keywords: Retrieve BM25 candidates from the cached index
    Service->>Service: Merge by ID and rerank with vector, BM25, entity, and time signals
    Service-->>API: Return ranked facts and their source IDs
    API-->>Reader: Return the search results
    Reader-->>User: Atlas chose SQLite
```

REST uses `POST /v1/ingestions` and `POST /v1/memories/search`. MCP exposes the same operations as `ingest_source` and `search_memories`. If processing fails after the source is saved, the writer can retry with the same key.

See the [code tree](architecture.md) for the modules behind this flow.
