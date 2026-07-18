"""Cost estimation for a single completed chat request."""

from __future__ import annotations

from llm_gateway.cost.pricing import PricingTable, get_rate


def compute_cost(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    pricing_table: PricingTable,
) -> float:
    """Estimate the dollar cost of a request from its token counts.

    Raises ValueError if token counts are negative, since a negative token
    count can only indicate a bug upstream and should never be silently
    priced as zero.
    """
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("token counts must not be negative")

    rate = get_rate(provider, model, pricing_table)
    input_cost = (prompt_tokens / 1000) * rate.input_per_1k
    output_cost = (completion_tokens / 1000) * rate.output_per_1k
    return round(input_cost + output_cost, 8)
