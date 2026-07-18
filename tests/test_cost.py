"""Unit tests for cost calculation."""

from __future__ import annotations

import pytest

from llm_gateway.cost.calculator import compute_cost
from llm_gateway.cost.pricing import FALLBACK_RATE, TokenRate


def test_computes_known_model_cost() -> None:
    pricing = {("openai", "gpt-4o-mini"): TokenRate(input_per_1k=0.001, output_per_1k=0.002)}

    cost = compute_cost("openai", "gpt-4o-mini", prompt_tokens=1000, completion_tokens=500, pricing_table=pricing)

    assert cost == pytest.approx(0.001 + 0.001)


def test_zero_tokens_costs_nothing() -> None:
    pricing = {("openai", "gpt-4o-mini"): TokenRate(input_per_1k=0.001, output_per_1k=0.002)}

    cost = compute_cost("openai", "gpt-4o-mini", prompt_tokens=0, completion_tokens=0, pricing_table=pricing)

    assert cost == 0.0


def test_unknown_model_falls_back_to_default_rate() -> None:
    cost = compute_cost("openai", "some-new-model", prompt_tokens=1000, completion_tokens=1000, pricing_table={})

    expected = FALLBACK_RATE.input_per_1k + FALLBACK_RATE.output_per_1k
    assert cost == pytest.approx(expected)


def test_negative_tokens_raise_value_error() -> None:
    with pytest.raises(ValueError):
        compute_cost("openai", "gpt-4o-mini", prompt_tokens=-1, completion_tokens=0, pricing_table={})
