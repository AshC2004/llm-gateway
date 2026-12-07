"""Direct tests for the real OpenAI-compatible adapter via httpx.MockTransport (offline)."""

from __future__ import annotations

import httpx
import pytest

from llm_gateway.providers.base import ProviderMessage, ProviderRequest
from llm_gateway.providers.errors import PermanentProviderError, TransientProviderError
from llm_gateway.providers.openai_compatible import OpenAICompatibleProvider


def _request() -> ProviderRequest:
    return ProviderRequest(
        model="gpt-4o-mini",
        messages=(ProviderMessage(role="user", content="hi"),),
        temperature=0.0,
        max_tokens=None,
    )


def _provider(handler) -> OpenAICompatibleProvider:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAICompatibleProvider("test", "https://api.test/v1", "sk-test", client=client)


def _ok_body() -> dict:
    return {
        "model": "gpt-4o-mini",
        "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 14, "completion_tokens": 7},
    }


@pytest.mark.asyncio
async def test_transport_read_error_is_transient() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadError("connection reset mid-response")

    with pytest.raises(TransientProviderError):
        await _provider(handler).complete(_request())


@pytest.mark.asyncio
async def test_remote_protocol_error_is_transient() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.RemoteProtocolError("server disconnected")

    with pytest.raises(TransientProviderError):
        await _provider(handler).complete(_request())


@pytest.mark.asyncio
async def test_timeout_is_transient() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow")

    with pytest.raises(TransientProviderError):
        await _provider(handler).complete(_request())


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_retryable_statuses(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="busy")

    with pytest.raises(TransientProviderError):
        await _provider(handler).complete(_request())


@pytest.mark.asyncio
async def test_permanent_status_not_retried() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="bad key")

    with pytest.raises(PermanentProviderError):
        await _provider(handler).complete(_request())


@pytest.mark.asyncio
async def test_usage_null_does_not_crash() -> None:
    body = _ok_body()
    body["usage"] = None

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    result = await _provider(handler).complete(_request())
    assert result.content == "hello"
    assert result.prompt_tokens == 0
    assert result.completion_tokens == 0


@pytest.mark.asyncio
async def test_malformed_body_is_permanent() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"no": "choices"})

    with pytest.raises(PermanentProviderError):
        await _provider(handler).complete(_request())


@pytest.mark.asyncio
async def test_success_parses_usage_and_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-test"
        return httpx.Response(200, json=_ok_body())

    result = await _provider(handler).complete(_request())
    assert result.model == "gpt-4o-mini"
    assert result.prompt_tokens == 14
    assert result.completion_tokens == 7
    assert result.finish_reason == "stop"