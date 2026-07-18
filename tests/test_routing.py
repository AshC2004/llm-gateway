"""Unit tests for the router: explicit mapping, round robin, and fallback order."""

from __future__ import annotations

import pytest

from llm_gateway.gateway.models import UnknownModelError
from llm_gateway.gateway.router import ModelRoute, Router


def test_single_provider_route_returns_that_provider() -> None:
    router = Router({"gpt-4o": ModelRoute(model="gpt-4o", providers=("openai",))})

    assert router.resolve_order("gpt-4o", explicit_provider=None) == ["openai"]


def test_unknown_model_without_explicit_provider_raises() -> None:
    router = Router({})

    with pytest.raises(UnknownModelError):
        router.resolve_order("mystery-model", explicit_provider=None)


def test_explicit_provider_is_tried_first() -> None:
    router = Router({"auto": ModelRoute(model="auto", providers=("openai", "groq"))})

    order = router.resolve_order("auto", explicit_provider="groq")

    assert order[0] == "groq"
    assert set(order) == {"openai", "groq"}


def test_explicit_provider_with_no_route_uses_only_that_provider() -> None:
    router = Router({})

    order = router.resolve_order("some-model", explicit_provider="openai")

    assert order == ["openai"]


def test_round_robin_rotates_starting_provider_across_calls() -> None:
    router = Router({"auto": ModelRoute(model="auto", providers=("openai", "groq"))})

    first = router.resolve_order("auto", explicit_provider=None)
    second = router.resolve_order("auto", explicit_provider=None)
    third = router.resolve_order("auto", explicit_provider=None)

    assert first == ["openai", "groq"]
    assert second == ["groq", "openai"]
    assert third == ["openai", "groq"]


def test_round_robin_order_always_includes_full_fallback_chain() -> None:
    router = Router(
        {"auto": ModelRoute(model="auto", providers=("openai", "groq", "azure"))}
    )

    order = router.resolve_order("auto", explicit_provider=None)

    assert set(order) == {"openai", "groq", "azure"}
    assert len(order) == 3
