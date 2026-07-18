"""Gateway level request and response types.

These are plain dataclasses, independent of Pydantic or FastAPI, so the
routing and retry logic in this package has no dependency on the HTTP layer
and can be unit tested in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_gateway.providers.base import ProviderMessage


@dataclass(frozen=True)
class GatewayChatRequest:
    """A chat completion request as understood by the gateway core."""

    model: str
    messages: tuple[ProviderMessage, ...]
    provider: str | None = None
    temperature: float = 0.7
    max_tokens: int | None = None


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class GatewayChatResponse:
    """The result of a successful chat completion, including cost and timing."""

    content: str
    model: str
    provider: str
    usage: TokenUsage
    cost_usd: float
    latency_ms: float
    finish_reason: str


class AllProvidersFailedError(Exception):
    """Raised when every candidate provider for a request has failed."""

    def __init__(self, attempts: list[str]) -> None:
        self.attempts = attempts
        joined = "; ".join(attempts)
        super().__init__(f"all providers failed for this request: {joined}")


class UnknownModelError(Exception):
    """Raised when a model has no configured route and no explicit provider."""

    def __init__(self, model: str) -> None:
        self.model = model
        super().__init__(f"no route configured for model '{model}'")
