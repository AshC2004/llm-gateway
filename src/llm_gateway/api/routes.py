"""HTTP routes exposed by the gateway."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query

from llm_gateway.api.dependencies import get_gateway_service, get_repository
from llm_gateway.api.schemas import (
    ChatCompletionRequestPayload,
    ChatCompletionResponsePayload,
    SpendSummaryResponsePayload,
    SpendSummaryRowPayload,
    UsagePayload,
)
from llm_gateway.gateway.models import (
    AllProvidersFailedError,
    GatewayChatRequest,
    UnknownModelError,
)
from llm_gateway.gateway.service import GatewayService
from llm_gateway.providers.base import ProviderMessage
from llm_gateway.storage.repository import RequestLogRepository

router = APIRouter()


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponsePayload,
    responses={
        400: {"description": "Unknown model or invalid routing configuration"},
        502: {"description": "All configured providers failed"},
    },
)
async def create_chat_completion(
    payload: ChatCompletionRequestPayload,
    service: GatewayService = Depends(get_gateway_service),
) -> ChatCompletionResponsePayload:
    gateway_request = GatewayChatRequest(
        model=payload.model,
        messages=tuple(
            ProviderMessage(role=message.role, content=message.content)
            for message in payload.messages
        ),
        provider=payload.provider,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )

    try:
        result = await service.chat_completion(gateway_request)
    except UnknownModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AllProvidersFailedError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatCompletionResponsePayload(
        model=result.model,
        provider=result.provider,
        content=result.content,
        usage=UsagePayload(
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            total_tokens=result.usage.total_tokens,
        ),
        cost_usd=result.cost_usd,
        latency_ms=result.latency_ms,
        finish_reason=result.finish_reason,
    )


@router.get("/v1/spend", response_model=SpendSummaryResponsePayload)
async def get_spend_summary(
    since: datetime | None = Query(
        default=None, description="Start of the window, ISO 8601, defaults to 24h ago"
    ),
    until: datetime | None = Query(
        default=None, description="End of the window, ISO 8601, defaults to now"
    ),
    repository: RequestLogRepository = Depends(get_repository),
) -> SpendSummaryResponsePayload:
    resolved_until = until or datetime.now(UTC)
    resolved_since = since or (resolved_until - timedelta(hours=24))

    rows = await repository.summarize_spend(
        resolved_since.isoformat(), resolved_until.isoformat()
    )
    total_cost = round(sum(row.total_cost_usd for row in rows), 8)

    return SpendSummaryResponsePayload(
        since=resolved_since.isoformat(),
        until=resolved_until.isoformat(),
        rows=[
            SpendSummaryRowPayload(
                provider=row.provider,
                model=row.model,
                request_count=row.request_count,
                total_cost_usd=row.total_cost_usd,
                total_tokens=row.total_tokens,
            )
            for row in rows
        ],
        total_cost_usd=total_cost,
    )
