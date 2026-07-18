"""Common provider interface that every backend adapter implements.

Keeping this interface small and dependency free is what makes the gateway
testable without real API keys: a fake provider that satisfies the same
contract can stand in for a real one in tests.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderMessage:
    """A single chat message, mirroring the OpenAI style message shape."""

    role: str
    content: str


@dataclass(frozen=True)
class ProviderRequest:
    """A normalized chat completion request handed to a provider client."""

    model: str
    messages: tuple[ProviderMessage, ...]
    temperature: float
    max_tokens: int | None


@dataclass(frozen=True)
class ProviderResult:
    """A normalized chat completion result returned by a provider client."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


class ProviderClient(ABC):
    """Abstract interface every LLM provider adapter must implement."""

    name: str

    @abstractmethod
    async def complete(self, request: ProviderRequest) -> ProviderResult:
        """Execute a chat completion request against the provider."""

    async def aclose(self) -> None:
        """Release any held resources, such as HTTP connections.

        Providers that do not hold resources can rely on this no-op default.
        """
        return None
