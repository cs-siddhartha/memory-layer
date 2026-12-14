"""Record a decision over REST and retrieve it from a separate MCP client."""

import argparse
import asyncio
import json
import os

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client


async def write_decision(
    url: str, scope: dict[str, str], token: str, key: str, decision: str
) -> None:
    """Print the source ID for the MCP reader and reuse the same key on retries."""
    async with httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {token}"}, timeout=60
    ) as http:
        response = await http.post(
            f"{url}/v1/ingestions",
            headers={"Idempotency-Key": key},
            json=scope
            | {
                "harness_id": "http-cli",
                "messages": [{"role": "user", "content": decision}],
            },
        )
        response.raise_for_status()
        print(json.dumps(response.json(), indent=2))


async def read_decision(
    url: str, scope: dict[str, str], token: str, event_id: str, query: str
) -> None:
    """Read from the source written by the HTTP harness and show its stored origin."""
    async with httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {token}"}, timeout=60
    ) as http:
        transport = streamable_http_client(f"{url}/mcp", http_client=http)
        async with Client(transport) as mcp:
            matches = await mcp.call_tool(
                "search_memories",
                {
                    "search": scope
                    | {"query": query, "source_event_id": event_id, "limit": 3}
                },
            )
            if matches.is_error:
                raise SystemExit(matches.content)
            source = await mcp.call_tool("get_source", scope | {"event_id": event_id})
            if source.is_error:
                raise SystemExit(source.content)
            print(
                json.dumps(
                    {
                        "source": source.structured_content,
                        "matches": matches.structured_content,
                    },
                    indent=2,
                )
            )


def main() -> None:
    """Accept a separate token for each transport so grants can be exercised independently."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--owner", required=True)
    parser.add_argument("--scope", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser(
        "write", help="Write via HTTP using MEMORY_LAYER_HTTP_TOKEN."
    )
    write.add_argument("key", help="Stable idempotency key for this decision.")
    write.add_argument("decision")
    read = commands.add_parser(
        "read", help="Search via MCP using MEMORY_LAYER_MCP_TOKEN."
    )
    read.add_argument("event_id", help="The source_event_id printed by write.")
    read.add_argument("query")
    args = parser.parse_args()
    token_name = (
        "MEMORY_LAYER_HTTP_TOKEN"
        if args.command == "write"
        else "MEMORY_LAYER_MCP_TOKEN"
    )
    token = os.environ.get(token_name)
    if not token:
        parser.error(f"Set {token_name} to the configured client token")
    scope = {"owner_id": args.owner, "scope_id": args.scope}
    url = args.url.rstrip("/")
    if args.command == "write":
        asyncio.run(write_decision(url, scope, token, args.key, args.decision))
    else:
        asyncio.run(read_decision(url, scope, token, args.event_id, args.query))


if __name__ == "__main__":
    main()
