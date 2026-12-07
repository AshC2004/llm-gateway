"""FastAPI application factory.

`create_app` accepts an optional pre-built `GatewayService` and
`RequestLogRepository`, which is what lets the test suite exercise the full
HTTP stack against fake providers without ever touching a real database
file or a real network call. When called with no arguments it wires up the
production configuration from environment variables.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from llm_gateway.api.routes import router
from llm_gateway.config import Settings, build_default_router, build_provider_registry
from llm_gateway.cost.pricing import DEFAULT_PRICING
from llm_gateway.gateway.service import GatewayService
from llm_gateway.providers.base import ProviderClient
from llm_gateway.storage.db import get_connection, initialize_schema
from llm_gateway.storage.repository import RequestLogRepository


def create_app(
    service: GatewayService | None = None,
    repository: RequestLogRepository | None = None,
    providers: dict[str, ProviderClient] | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    If `service` and `repository` are not supplied, real providers and a
    real SQLite file are constructed from `Settings.from_env()`.
    """
    resolved_providers = providers if providers is not None else {}
    owns_providers = providers is None and service is None
    owns_connection = service is None or repository is None
    connection = None

    if service is None or repository is None:
        settings = Settings.from_env()
        connection = get_connection(settings.db_path)
        initialize_schema(connection)
        built_repository = RequestLogRepository(connection)
        built_providers = (
            build_provider_registry(settings) if owns_providers else resolved_providers
        )
        built_service = GatewayService(
            providers=built_providers,
            router=build_default_router(),
            repository=built_repository,
            pricing_table=DEFAULT_PRICING,
            max_retries=settings.max_retries,
            base_delay_seconds=settings.base_delay_seconds,
        )
        service = service or built_service
        repository = repository or built_repository
        resolved_providers = resolved_providers or built_providers

    owned_connection = connection if owns_connection else None

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        for provider in resolved_providers.values():
            await provider.aclose()
        if owned_connection is not None:
            owned_connection.close()

    app = FastAPI(
        title="llm-gateway",
        description="A lightweight multi-provider LLM request gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.gateway_service = service
    app.state.repository = repository
    app.include_router(router)
    return app
