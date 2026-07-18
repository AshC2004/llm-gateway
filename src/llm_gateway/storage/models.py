"""Data transfer objects for the storage layer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestLogEntry:
    """One row describing a completed or failed gateway request."""

    timestamp: str
    provider: str
    model: str
    status: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    error_message: str | None = None


@dataclass(frozen=True)
class SpendSummaryRow:
    """Aggregated spend for one provider and model over a time window."""

    provider: str
    model: str
    request_count: int
    total_cost_usd: float
    total_tokens: int
