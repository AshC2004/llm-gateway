"""FastAPI dependency providers.

The gateway service and log repository are attached to `app.state` at
startup (see `llm_gateway.main`) and retrieved here, which keeps route
handlers free of any global state and easy to test with an app built from
a fully injected service.
"""

from __future__ import annotations

from fastapi import Request

from llm_gateway.gateway.service import GatewayService
from llm_gateway.storage.repository import RequestLogRepository


def get_gateway_service(request: Request) -> GatewayService:
    return request.app.state.gateway_service


def get_repository(request: Request) -> RequestLogRepository:
    return request.app.state.repository
