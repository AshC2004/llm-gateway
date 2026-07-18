"""A provider adapter for any backend that speaks the OpenAI chat API shape.

Both OpenAI and Groq expose an HTTP API with an identical request and
response schema for chat completions, so a single adapter implementation
covers both. Provider specific modules only supply the base URL, the
environment variable name for the API key, and a display name.
"""

from __future__ import annotations

import httpx

from llm_gateway.providers.base import ProviderClient, ProviderRequest, ProviderResult
from llm_gateway.providers.errors import PermanentProviderError, TransientProviderError

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class OpenAICompatibleProvider(ProviderClient):
    """Chat completion client for OpenAI compatible HTTP APIs."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def complete(self, request: ProviderRequest) -> ProviderResult:
        payload: dict[str, object] = {
            "model": request.model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        try:
            response = await self._client.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            raise TransientProviderError(
                f"{self.name} request failed to connect: {exc}"
            ) from exc

        if response.status_code in _RETRYABLE_STATUS_CODES:
            raise TransientProviderError(
                f"{self.name} returned retryable status {response.status_code}: "
                f"{response.text}"
            )
        if response.status_code >= 400:
            raise PermanentProviderError(
                f"{self.name} returned status {response.status_code}: {response.text}"
            )

        try:
            body = response.json()
            choice = body["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason", "stop")
            usage = body.get("usage", {})
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
            model = body.get("model", request.model)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise PermanentProviderError(
                f"{self.name} returned an unparseable response body: {exc}"
            ) from exc

        return ProviderResult(
            content=content,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
