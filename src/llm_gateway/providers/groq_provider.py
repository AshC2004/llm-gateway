"""Factory for the Groq provider adapter."""

from __future__ import annotations

from llm_gateway.providers.openai_compatible import OpenAICompatibleProvider

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def create_groq_provider(
    api_key: str,
    base_url: str = DEFAULT_GROQ_BASE_URL,
    timeout_seconds: float = 30.0,
) -> OpenAICompatibleProvider:
    """Build a provider client for the Groq chat completions API."""
    return OpenAICompatibleProvider(
        name="groq",
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
    )
