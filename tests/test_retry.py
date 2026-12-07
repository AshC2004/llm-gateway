"""Unit tests for exponential backoff retry logic."""

from __future__ import annotations

import pytest

from llm_gateway.gateway.retry import with_retry
from llm_gateway.providers.errors import PermanentProviderError, TransientProviderError


async def _instant_sleep(_: float) -> None:
    return None


@pytest.mark.asyncio
async def test_succeeds_on_first_try() -> None:
    calls = 0

    async def operation() -> str:
        nonlocal calls
        calls += 1
        return "ok"

    result = await with_retry(operation, max_retries=3, base_delay_seconds=0.01, sleep=_instant_sleep)

    assert result == "ok"
    assert calls == 1


@pytest.mark.asyncio
async def test_retries_transient_failures_then_succeeds() -> None:
    calls = 0

    async def operation() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise TransientProviderError("temporary")
        return "ok"

    result = await with_retry(operation, max_retries=3, base_delay_seconds=0.01, sleep=_instant_sleep)

    assert result == "ok"
    assert calls == 3


@pytest.mark.asyncio
async def test_raises_after_exhausting_retries() -> None:
    calls = 0

    async def operation() -> str:
        nonlocal calls
        calls += 1
        raise TransientProviderError("always fails")

    with pytest.raises(TransientProviderError):
        await with_retry(operation, max_retries=2, base_delay_seconds=0.01, sleep=_instant_sleep)

    assert calls == 3  # initial attempt plus 2 retries


@pytest.mark.asyncio
async def test_permanent_error_is_not_retried() -> None:
    calls = 0

    async def operation() -> str:
        nonlocal calls
        calls += 1
        raise PermanentProviderError("bad request")

    with pytest.raises(PermanentProviderError):
        await with_retry(operation, max_retries=3, base_delay_seconds=0.01, sleep=_instant_sleep)

    assert calls == 1


@pytest.mark.asyncio
async def test_backoff_delays_double_with_jitter_bounds() -> None:
    delays: list[float] = []

    async def recording_sleep(delay: float) -> None:
        delays.append(delay)

    async def operation() -> str:
        raise TransientProviderError("always fails")

    with pytest.raises(TransientProviderError):
        await with_retry(operation, max_retries=3, base_delay_seconds=0.1, sleep=recording_sleep)

    assert len(delays) == 3
    for delay, base in zip(delays, [0.1, 0.2, 0.4]):
        assert base * 0.5 <= delay <= base * 1.5
