"""Replay providers, inject failures, and collect token usage for the evaluation."""

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx2

from evaluation.fixtures import LOGIN, SSO, replay_fact
from main.embeddings import EMBEDDING_DIMENSIONS

ProviderKind = Literal["extraction", "embedding"]


@dataclass
class Usage:
    """Collect reported usage and distinguish missing metering from zero tokens."""

    extraction_input: int = 0
    extraction_output: int = 0
    embedding_input: int = 0
    requests: int = 0
    metered_requests: int = 0
    models: set[str] = field(default_factory=set)

    async def record(self, kind: ProviderKind, response: httpx2.Response) -> None:
        """Read provider usage without retaining model prompts or outputs."""
        self.requests += 1
        await response.aread()
        try:
            payload = response.json()
        except ValueError:
            return
        if not isinstance(payload, dict):
            return
        if isinstance(model := payload.get("model"), str):
            self.models.add(model)
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens", 0 if kind == "embedding" else None)
        if type(prompt) is not int or type(completion) is not int:
            return
        self.metered_requests += 1
        if kind == "extraction":
            self.extraction_input += prompt
            self.extraction_output += completion
        else:
            self.embedding_input += prompt

    def report(self, rates: tuple[float, float, float]) -> dict[str, Any]:
        """Estimate list-price cost for metered calls using dollars per million tokens."""
        totals = (self.extraction_input, self.extraction_output, self.embedding_input)
        return {
            "models": sorted(self.models),
            "requests": self.requests,
            "metered_requests": self.metered_requests,
            "extraction_input_tokens": self.extraction_input,
            "extraction_output_tokens": self.extraction_output,
            "embedding_input_tokens": self.embedding_input,
            "rates_usd_per_million": dict(
                zip(
                    ("extraction_input", "extraction_output", "embedding_input"),
                    rates,
                    strict=True,
                )
            ),
            "estimated_metered_cost_usd": (
                round(
                    sum(
                        tokens * rate
                        for tokens, rate in zip(totals, rates, strict=True)
                    )
                    / 1_000_000,
                    8,
                )
                if self.metered_requests
                else None
            ),
        }


@dataclass
class ReplayProviders:
    """Return fixed answers and pause a request after its source has been staged."""

    fail_extraction: bool = False
    invalid_embedding: bool = False
    pause_extraction: bool = False
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    resume: asyncio.Event = field(default_factory=asyncio.Event)

    async def extract(self, request: httpx2.Request) -> httpx2.Response:
        """Emulate the production Chat Completions contract and its failure cases."""
        if self.pause_extraction:
            self.entered.set()
            await self.resume.wait()
        if self.fail_extraction:
            return httpx2.Response(
                502, json={"detail": "private fixture provider error"}
            )
        payload = json.loads(request.content)
        messages = json.loads(payload["messages"][1]["content"])["messages"]
        facts = []
        for message in messages:
            fact = replay_fact(message["text"], message["message_index"])
            if fact is not None:
                facts.append(fact)
            if message["text"] == "Evidence validation probe.":
                facts.append(
                    {
                        "message_index": 0,
                        "quote": "Fabricated detail.",
                        "temporal": None,
                        "entities": [],
                    }
                )
        return httpx2.Response(
            200,
            json={
                "model": "fixture-extraction",
                "usage": {"prompt_tokens": 120, "completion_tokens": 35},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps({"facts": facts})},
                    }
                ],
            },
        )

    async def embed(self, request: httpx2.Request) -> httpx2.Response:
        """Return controlled similarities and optionally invalidate a write batch."""
        payload = json.loads(request.content)
        inputs = payload["input"]
        batch = inputs if isinstance(inputs, list) else [inputs]
        data = [
            {"index": index, "embedding": _vector(value)}
            for index, value in enumerate(batch)
        ]
        if self.invalid_embedding and isinstance(inputs, list):
            data.pop()
        return httpx2.Response(
            200,
            json={
                "model": payload["model"],
                "usage": {"prompt_tokens": sum(len(value.split()) for value in batch)},
                "data": data,
            },
        )


def _vector(text: str) -> list[float]:
    """Assign vectors that demonstrate a ranking change and a candidate recall miss."""
    vector = [0.0] * EMBEDDING_DIMENSIONS
    value = text.casefold()
    if text == SSO:
        vector[0], vector[1] = 0.8, 0.6
        return vector
    if text == LOGIN or "sso" in value or "login" in value:
        index = 0
    elif "prefer" in value or "drink" in value:
        index = 2
    elif "work" in value or "employer" in value:
        index = 3
    elif value == "auth-217":
        index = 4
    elif "auth-217" in value:
        index = 5
    elif "sqlite" in value or "local cache" in value:
        index = 6
    elif "pet" in value:
        index = 7
    else:
        index = 8
    vector[index] = 1.0
    return vector
