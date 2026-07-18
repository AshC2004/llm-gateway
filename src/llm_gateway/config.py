"""Environment driven configuration and default wiring for the gateway.

Provider API keys are read from environment variables only, never
hardcoded, and are not required for the test suite since tests build a
`GatewayService` directly with fake providers instead of going through
`build_provider_registry`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from llm_gateway.gateway.router import ModelRoute, Router
from llm_gateway.providers.base import ProviderClient
from llm_gateway.providers.groq_provider import DEFAULT_GROQ_BASE_URL, create_groq_provider
from llm_gateway.providers.openai_provider import (
    DEFAULT_OPENAI_BASE_URL,
    create_openai_provider,
)

DEFAULT_DB_PATH = "gateway.db"
DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_DELAY_SECONDS = 0.5
DEFAULT_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class Settings:
    """Runtime configuration sourced from environment variables."""

    openai_api_key: str | None = None
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL
    groq_api_key: str | None = None
    groq_base_url: str = DEFAULT_GROQ_BASE_URL
    db_path: str = DEFAULT_DB_PATH
    max_retries: int = DEFAULT_MAX_RETRIES
    base_delay_seconds: float = DEFAULT_BASE_DELAY_SECONDS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            openai_api_key=os.environ.get("OPENAI_API_KEY"),
            openai_base_url=os.environ.get("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
            groq_api_key=os.environ.get("GROQ_API_KEY"),
            groq_base_url=os.environ.get("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL),
            db_path=os.environ.get("GATEWAY_DB_PATH", DEFAULT_DB_PATH),
            max_retries=int(os.environ.get("GATEWAY_MAX_RETRIES", DEFAULT_MAX_RETRIES)),
            base_delay_seconds=float(
                os.environ.get("GATEWAY_BASE_DELAY_SECONDS", DEFAULT_BASE_DELAY_SECONDS)
            ),
            timeout_seconds=float(
                os.environ.get("GATEWAY_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
            ),
        )


def build_provider_registry(settings: Settings) -> dict[str, ProviderClient]:
    """Build the real provider clients that are configured via env vars.

    A provider is only registered if its API key is present, so a partial
    deployment (for example, only OPENAI_API_KEY set) still starts cleanly
    and simply has fewer routing candidates available.
    """
    registry: dict[str, ProviderClient] = {}
    if settings.openai_api_key:
        registry["openai"] = create_openai_provider(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout_seconds=settings.timeout_seconds,
        )
    if settings.groq_api_key:
        registry["groq"] = create_groq_provider(
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url,
            timeout_seconds=settings.timeout_seconds,
        )
    return registry


def build_default_router() -> Router:
    """The default model to provider routing table shipped with the gateway."""
    routes: dict[str, ModelRoute] = {
        "gpt-4o": ModelRoute(model="gpt-4o", providers=("openai",)),
        "gpt-4o-mini": ModelRoute(model="gpt-4o-mini", providers=("openai",)),
        "gpt-3.5-turbo": ModelRoute(model="gpt-3.5-turbo", providers=("openai",)),
        "llama-3.1-8b-instant": ModelRoute(
            model="llama-3.1-8b-instant", providers=("groq",)
        ),
        "llama-3.3-70b-versatile": ModelRoute(
            model="llama-3.3-70b-versatile", providers=("groq",)
        ),
        # A demo route that shows round robin plus fallback across two
        # providers for the same logical model name.
        "auto": ModelRoute(model="auto", providers=("openai", "groq")),
    }
    return Router(routes)
