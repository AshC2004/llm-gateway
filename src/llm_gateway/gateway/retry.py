"""Retry with exponential backoff for transient provider failures.

Permanent errors are never retried here, they propagate immediately so the
caller can move on to a fallback provider without wasting time.
"""

from __future__ import annotations

import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

from llm_gateway.providers.errors import TransientProviderError

T = TypeVar("T")

SleepFn = Callable[[float], Awaitable[None]]


async def with_retry(
    operation: Callable[[], Awaitable[T]],
    max_retries: int,
    base_delay_seconds: float,
    sleep: SleepFn,
) -> T:
    """Run `operation`, retrying on TransientProviderError with backoff.

    The delay before attempt N (0 indexed) is `base_delay_seconds * 2**N`
    with jitter in [0.5x, 1.5x] to avoid synchronized retry storms.
    After `max_retries` retries have been exhausted, the last exception is
    re-raised to the caller.
    """
    attempt = 0
    while True:
        try:
            return await operation()
        except TransientProviderError:
            if attempt >= max_retries:
                raise
            delay = base_delay_seconds * (2**attempt) * random.uniform(0.5, 1.5)
            await sleep(delay)
            attempt += 1
