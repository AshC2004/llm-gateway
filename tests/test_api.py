"""Integration tests for the FastAPI application, using TestClient against
an app built entirely from fake providers and an in memory database.
"""

from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from llm_gateway.cost.pricing import DEFAULT_PRICING
from llm_gateway.gateway.router import ModelRoute, Router
from llm_gateway.gateway.service import GatewayService
from llm_gateway.main import create_app
from llm_gateway.providers.fake_provider import FakeProvider, default_success
from llm_gateway.storage.db import initialize_schema
from llm_gateway.storage.repository import RequestLogRepository


async def _instant_sleep(_: float) -> None:
    return None


@pytest.fixture
def client() -> TestClient:
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.row_factory = sqlite3.Row
    initialize_schema(connection)
    repository = RequestLogRepository(connection)

    provider = FakeProvider("openai", [default_success(model="gpt-4o-mini")])
    router = Router({"gpt-4o-mini": ModelRoute(model="gpt-4o-mini", providers=("openai",))})
    service = GatewayService(
        providers={"openai": provider},
        router=router,
        repository=repository,
        pricing_table=DEFAULT_PRICING,
        max_retries=1,
        base_delay_seconds=0.0,
        sleep=_instant_sleep,
    )

    app = create_app(service=service, repository=repository, providers={"openai": provider})
    with TestClient(app) as test_client:
        yield test_client


def test_healthz(client: TestClient) -> None:
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_completion_success(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "openai"
    assert body["content"] == "This is a fake response."
    assert body["usage"]["total_tokens"] == 15
    assert body["cost_usd"] > 0


def test_chat_completion_rejects_empty_messages(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": []},
    )

    assert response.status_code == 422


def test_chat_completion_rejects_blank_content(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "   "}]},
    )

    assert response.status_code == 422


def test_chat_completion_unknown_model_returns_400(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 400


def test_spend_endpoint_reflects_logged_requests(client: TestClient) -> None:
    client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )

    response = client.get("/v1/spend")

    assert response.status_code == 200
    body = response.json()
    assert body["total_cost_usd"] > 0
    assert body["rows"][0]["provider"] == "openai"
