"""Shared fixtures for the test suite.

Every fixture here avoids the network and real credentials: the SQLite
database lives in memory and providers are `FakeProvider` instances
configured per test.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator

import pytest

from llm_gateway.cost.pricing import DEFAULT_PRICING
from llm_gateway.gateway.router import ModelRoute, Router
from llm_gateway.gateway.service import GatewayService
from llm_gateway.providers.base import ProviderClient
from llm_gateway.storage.db import initialize_schema
from llm_gateway.storage.repository import RequestLogRepository


@pytest.fixture
def db_connection() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.row_factory = sqlite3.Row
    initialize_schema(connection)
    yield connection
    connection.close()


@pytest.fixture
def repository(db_connection: sqlite3.Connection) -> RequestLogRepository:
    return RequestLogRepository(db_connection)


async def _instant_sleep(_: float) -> None:
    """A sleep replacement that never actually waits, for fast tests."""
    return None


@pytest.fixture
def instant_sleep():
    return _instant_sleep


def make_service(
    providers: dict[str, ProviderClient],
    routes: dict[str, ModelRoute],
    repository: RequestLogRepository,
    max_retries: int = 3,
    base_delay_seconds: float = 0.01,
) -> GatewayService:
    return GatewayService(
        providers=providers,
        router=Router(routes),
        repository=repository,
        pricing_table=DEFAULT_PRICING,
        max_retries=max_retries,
        base_delay_seconds=base_delay_seconds,
        sleep=_instant_sleep,
    )
