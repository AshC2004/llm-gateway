"""Integration style tests for GatewayService: retries, fallback, and logging,
all driven through fake providers so no network or credentials are needed.
"""

from __future__ import annotations

import pytest

from llm_gateway.gateway.models import AllProvidersFailedError, GatewayChatRequest
from llm_gateway.gateway.router import ModelRoute
from llm_gateway.providers.base import ProviderMessage
from llm_gateway.providers.fake_provider import FakeProvider, default_success
from tests.conftest import make_service


def _chat_request(model: str = "auto", provider: str | None = None) -> GatewayChatRequest:
    return GatewayChatRequest(
        model=model,
        messages=(ProviderMessage(role="user", content="hello there"),),
        provider=provider,
    )


@pytest.mark.asyncio
async def test_successful_completion_is_logged_with_cost(repository) -> None:
    provider = FakeProvider("openai", [default_success(model="gpt-4o-mini")])
    routes = {"auto": ModelRoute(model="auto", providers=("openai",))}
    service = make_service({"openai": provider}, routes, repository)

    response = await service.chat_completion(_chat_request())

    assert response.provider == "openai"
    assert response.content == "This is a fake response."
    assert response.usage.total_tokens == 15
    assert response.cost_usd > 0

    summary = await repository.summarize_spend("1970-01-01", "2999-01-01")
    assert len(summary) == 1
    assert summary[0].provider == "openai"
    assert summary[0].request_count == 1


@pytest.mark.asyncio
async def test_retries_transient_error_then_succeeds(repository) -> None:
    provider = FakeProvider("openai", ["transient", "transient", default_success()])
    routes = {"auto": ModelRoute(model="auto", providers=("openai",))}
    service = make_service({"openai": provider}, routes, repository, max_retries=3)

    response = await service.chat_completion(_chat_request())

    assert response.provider == "openai"
    assert provider.call_count == 3


@pytest.mark.asyncio
async def test_falls_back_to_secondary_provider_after_primary_exhausts_retries(
    repository,
) -> None:
    primary = FakeProvider("openai", ["transient", "transient", "transient"])
    secondary = FakeProvider("groq", [default_success(model="llama-3.1-8b-instant")])
    routes = {"auto": ModelRoute(model="auto", providers=("openai", "groq"))}
    service = make_service(
        {"openai": primary, "groq": secondary}, routes, repository, max_retries=1
    )

    response = await service.chat_completion(_chat_request())

    assert response.provider == "groq"
    assert primary.call_count == 2  # initial attempt plus 1 retry
    assert secondary.call_count == 1


@pytest.mark.asyncio
async def test_permanent_error_skips_straight_to_fallback(repository) -> None:
    primary = FakeProvider("openai", ["permanent"])
    secondary = FakeProvider("groq", [default_success()])
    routes = {"auto": ModelRoute(model="auto", providers=("openai", "groq"))}
    service = make_service(
        {"openai": primary, "groq": secondary}, routes, repository, max_retries=3
    )

    response = await service.chat_completion(_chat_request())

    assert response.provider == "groq"
    assert primary.call_count == 1  # no retries attempted for a permanent error


@pytest.mark.asyncio
async def test_all_providers_failing_raises_and_logs_errors(repository) -> None:
    primary = FakeProvider("openai", ["permanent"])
    secondary = FakeProvider("groq", ["permanent"])
    routes = {"auto": ModelRoute(model="auto", providers=("openai", "groq"))}
    service = make_service(
        {"openai": primary, "groq": secondary}, routes, repository, max_retries=1
    )

    with pytest.raises(AllProvidersFailedError):
        await service.chat_completion(_chat_request())

    summary = await repository.summarize_spend("1970-01-01", "2999-01-01")
    assert summary == []  # only successes count toward spend


@pytest.mark.asyncio
async def test_explicit_provider_overrides_round_robin(repository) -> None:
    openai_provider = FakeProvider("openai", [default_success(model="gpt-4o-mini")])
    groq_provider = FakeProvider("groq", [default_success(model="llama-3.1-8b-instant")])
    routes = {"auto": ModelRoute(model="auto", providers=("openai", "groq"))}
    service = make_service(
        {"openai": openai_provider, "groq": groq_provider}, routes, repository
    )

    response = await service.chat_completion(_chat_request(provider="groq"))

    assert response.provider == "groq"
    assert openai_provider.call_count == 0
