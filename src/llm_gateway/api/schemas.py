"""Pydantic request and response models for the HTTP API.

These validate every request at the boundary before it reaches the gateway
core, so malformed bodies are rejected with a clear 422 instead of causing
an unhandled exception deeper in the stack.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatMessagePayload(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value


class ChatCompletionRequestPayload(BaseModel):
    model: str = Field(min_length=1)
    messages: list[ChatMessagePayload] = Field(min_length=1)
    provider: str | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)


class UsagePayload(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponsePayload(BaseModel):
    model: str
    provider: str
    content: str
    usage: UsagePayload
    cost_usd: float
    latency_ms: float
    finish_reason: str


class ErrorPayload(BaseModel):
    error: str
    detail: str


class SpendSummaryRowPayload(BaseModel):
    provider: str
    model: str
    request_count: int
    total_cost_usd: float
    total_tokens: int


class SpendSummaryResponsePayload(BaseModel):
    since: str
    until: str
    rows: list[SpendSummaryRowPayload]
    total_cost_usd: float
