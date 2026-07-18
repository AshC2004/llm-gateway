"""The gateway service: ties routing, retries, cost tracking and logging
together into a single entry point used by both the HTTP API and tests.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from llm_gateway.cost.calculator import compute_cost
from llm_gateway.cost.pricing import PricingTable
from llm_gateway.gateway.models import (
    AllProvidersFailedError,
    GatewayChatRequest,
    GatewayChatResponse,
    TokenUsage,
)
from llm_gateway.gateway.retry import with_retry
from llm_gateway.gateway.router import Router
from llm_gateway.providers.base import ProviderClient, ProviderRequest
from llm_gateway.providers.errors import ProviderError
from llm_gateway.storage.models import RequestLogEntry
from llm_gateway.storage.repository import RequestLogRepository

logger = logging.getLogger(__name__)

ClockFn = Callable[[], float]
SleepFn = Callable[[float], Awaitable[None]]


class GatewayService:
    """Coordinates provider selection, retries, cost, and request logging."""

    def __init__(
        self,
        providers: dict[str, ProviderClient],
        router: Router,
        repository: RequestLogRepository,
        pricing_table: PricingTable,
        max_retries: int = 3,
        base_delay_seconds: float = 0.5,
        sleep: SleepFn = asyncio.sleep,
        clock: ClockFn = time.monotonic,
    ) -> None:
        self._providers = providers
        self._router = router
        self._repository = repository
        self._pricing_table = pricing_table
        self._max_retries = max_retries
        self._base_delay_seconds = base_delay_seconds
        self._sleep = sleep
        self._clock = clock

    async def chat_completion(self, request: GatewayChatRequest) -> GatewayChatResponse:
        order = self._router.resolve_order(request.model, request.provider)
        provider_request = ProviderRequest(
            model=request.model,
            messages=request.messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        failures: list[str] = []
        for provider_name in order:
            outcome = await self._try_provider(
                provider_name, provider_request, request.model
            )
            if outcome is not None:
                return outcome
            failures.append(provider_name)

        raise AllProvidersFailedError(failures)

    async def _try_provider(
        self,
        provider_name: str,
        provider_request: ProviderRequest,
        requested_model: str,
    ) -> GatewayChatResponse | None:
        provider = self._providers.get(provider_name)
        if provider is None:
            logger.warning("provider '%s' is not configured, skipping", provider_name)
            return None

        start = self._clock()
        try:
            result = await with_retry(
                lambda: provider.complete(provider_request),
                self._max_retries,
                self._base_delay_seconds,
                self._sleep,
            )
        except ProviderError as exc:
            latency_ms = (self._clock() - start) * 1000
            logger.warning("provider '%s' failed: %s", provider_name, exc)
            await self._repository.log_request(
                RequestLogEntry(
                    timestamp=_now_iso(),
                    provider=provider_name,
                    model=requested_model,
                    status="error",
                    latency_ms=latency_ms,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    cost_usd=0.0,
                    error_message=str(exc),
                )
            )
            return None

        latency_ms = (self._clock() - start) * 1000
        usage = TokenUsage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        )
        cost_usd = compute_cost(
            provider_name,
            result.model,
            result.prompt_tokens,
            result.completion_tokens,
            self._pricing_table,
        )
        await self._repository.log_request(
            RequestLogEntry(
                timestamp=_now_iso(),
                provider=provider_name,
                model=result.model,
                status="success",
                latency_ms=latency_ms,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=usage.total_tokens,
                cost_usd=cost_usd,
                error_message=None,
            )
        )
        return GatewayChatResponse(
            content=result.content,
            model=result.model,
            provider=provider_name,
            usage=usage,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            finish_reason=result.finish_reason,
        )


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()
