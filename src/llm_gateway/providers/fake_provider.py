"""A fake provider used by the test suite to avoid any network access.

The fake is configured with a sequence of outcomes: a `ProviderResult` for a
simulated success, or one of the string markers `"transient"` or
`"permanent"` for a simulated failure. Each call to `complete` consumes the
next outcome in the sequence, which lets tests script scenarios such as
"fail twice then succeed" without touching the network or real credentials.
"""

from __future__ import annotations

from collections import deque

from llm_gateway.providers.base import ProviderClient, ProviderRequest, ProviderResult
from llm_gateway.providers.errors import PermanentProviderError, TransientProviderError

FakeOutcome = ProviderResult | str


class FakeProvider(ProviderClient):
    """A scriptable provider client for tests."""

    def __init__(self, name: str, outcomes: list[FakeOutcome]) -> None:
        self.name = name
        self._outcomes: deque[FakeOutcome] = deque(outcomes)
        self.call_count = 0

    async def complete(self, request: ProviderRequest) -> ProviderResult:
        self.call_count += 1
        if not self._outcomes:
            raise PermanentProviderError(
                f"fake provider {self.name} has no more scripted outcomes"
            )
        outcome = self._outcomes.popleft()
        if outcome == "transient":
            raise TransientProviderError(f"{self.name} simulated transient failure")
        if outcome == "permanent":
            raise PermanentProviderError(f"{self.name} simulated permanent failure")
        assert isinstance(outcome, ProviderResult)
        return outcome


def default_success(model: str = "fake-model") -> ProviderResult:
    """A convenience factory for a plain successful provider result."""
    return ProviderResult(
        content="This is a fake response.",
        model=model,
        prompt_tokens=10,
        completion_tokens=5,
        finish_reason="stop",
    )
