"""Factory for the OpenAI provider adapter."""

from __future__ import annotations

from llm_gateway.providers.openai_compatible import OpenAICompatibleProvider

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


def create_openai_provider(
    api_key: str,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    timeout_seconds: float = 30.0,
) -> OpenAICompatibleProvider:
    """Build a provider client for the OpenAI chat completions API."""
    return OpenAICompatibleProvider(
        name="openai",
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
    )
