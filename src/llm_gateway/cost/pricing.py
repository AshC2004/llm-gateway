"""Per provider, per model token pricing.

Rates are expressed in US dollars per 1000 tokens, split by input (prompt)
and output (completion) tokens, matching how providers publish their price
sheets. Prices below are approximate list prices as of the writing of this
project and are meant to make cost tracking meaningful, not to be an exact
live feed. Operators can override or extend this table without touching
gateway logic.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenRate:
    """Dollar cost per 1000 tokens for a given model."""

    input_per_1k: float
    output_per_1k: float


PricingTable = dict[tuple[str, str], TokenRate]

DEFAULT_PRICING: PricingTable = {
    ("openai", "gpt-4o"): TokenRate(input_per_1k=0.0025, output_per_1k=0.010),
    ("openai", "gpt-4o-mini"): TokenRate(input_per_1k=0.00015, output_per_1k=0.0006),
    ("openai", "gpt-3.5-turbo"): TokenRate(input_per_1k=0.0005, output_per_1k=0.0015),
    ("groq", "llama-3.1-8b-instant"): TokenRate(
        input_per_1k=0.00005, output_per_1k=0.00008
    ),
    ("groq", "llama-3.3-70b-versatile"): TokenRate(
        input_per_1k=0.00059, output_per_1k=0.00079
    ),
}

# Applied when a (provider, model) pair is not found in the table, so an
# unrecognized or newly released model still produces a cost estimate
# instead of crashing the request.
FALLBACK_RATE = TokenRate(input_per_1k=0.001, output_per_1k=0.002)


def get_rate(provider: str, model: str, pricing_table: PricingTable) -> TokenRate:
    """Look up the token rate for a provider and model, with a safe default."""
    return pricing_table.get((provider, model), FALLBACK_RATE)
