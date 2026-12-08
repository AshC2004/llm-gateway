# llm-gateway

[![tests](https://github.com/AshC2004/llm-gateway/actions/workflows/tests.yml/badge.svg)](https://github.com/AshC2004/llm-gateway/actions/workflows/tests.yml)

A lightweight LLM request gateway. It exposes one unified `POST /v1/chat/completions`
endpoint, routes each request to a backend provider (OpenAI, Groq, or any other
OpenAI compatible API), retries transient failures with exponential backoff, falls
back to a secondary provider when a primary one keeps failing, logs every request to
SQLite, and estimates the dollar cost of every call from a per model pricing table.

It is built in the spirit of gateways like Portkey: a thin, provider agnostic layer
that sits in front of your LLM calls instead of scattering provider specific client
code across an application.

## Why this exists

Most teams that call more than one LLM provider end up rewriting the same plumbing
three times: a client per provider, ad hoc retry loops, and a spreadsheet to track
spend. This project puts that plumbing behind one interface, so switching providers,
adding a fallback, or answering "what did we spend on Groq last week" does not
require touching application code.

## Architecture

```
                         +-----------------------+
   client  ------------->  POST /v1/chat/completions
                         |     (FastAPI, Pydantic  |
                         |      request validation)|
                         +-----------+-------------+
                                     |
                                     v
                         +-----------------------+
                         |     GatewayService     |
                         |  (gateway/service.py)  |
                         +-----------+-------------+
                                     |
                 +-------------------+--------------------+
                 v                                         v
       +------------------+                     +----------------------+
       |      Router      |                     |   RequestLogRepository|
       | explicit mapping |                     |   (SQLite, async)     |
       | round robin      |                     +----------------------+
       | fallback order   |                                 ^
       +--------+---------+                                 |
                |                                            |
                v                                            |
       +------------------+     retry + backoff     +--------+-------+
       |  ProviderClient  |<------------------------>|  Cost Calculator|
       |  (ABC interface) |                          |  (pricing table)|
       +--------+---------+                          +-----------------+
                |
     +----------+-----------+
     v                       v
+-----------+       +----------------+
|  OpenAI   |       |     Groq       |
| adapter   |       |    adapter     |
+-----------+       +----------------+
     |                       |
     v                       v
 api.openai.com       api.groq.com
```

Request flow for `POST /v1/chat/completions`:

1. Pydantic validates the request body at the boundary and rejects malformed input
   with a 422 before it reaches any business logic.
2. The `Router` resolves an ordered list of candidate providers for the requested
   model: an explicit `provider` field wins outright, otherwise a configured model
   route is used, rotating its starting provider on each call (round robin) so load
   spreads across configured backends.
3. `GatewayService` tries each candidate in order. Transient failures (HTTP 429,
   5xx, timeouts) are retried in place with exponential backoff up to a configured
   max. Permanent failures (4xx other than 429) are not retried and move straight to
   the next candidate. If every candidate is exhausted, the request fails with a 502
   and the full chain of errors.
4. On success, token counts from the provider response are priced against a per
   provider, per model rate table to estimate cost.
5. Every attempt, successful or not, is written to SQLite: timestamp, provider,
   model, status, latency, token counts, and cost.

## Project layout

```
src/llm_gateway/
  providers/     provider interface (ABC) plus OpenAI, Groq, and fake adapters
  gateway/       routing, retry/backoff, and the GatewayService orchestrator
  cost/          pricing table and cost calculation
  storage/       SQLite schema, connection handling, and the log repository
  api/           FastAPI routes, Pydantic schemas, dependency wiring
  config.py      environment driven settings and default provider/router wiring
  main.py        FastAPI application factory
  cli.py         `llm-gateway serve` and `llm-gateway spend` commands
tests/           pytest suite: unit tests plus a FastAPI TestClient integration test
```

Each provider adapter implements the same `ProviderClient` abstract base class
(`src/llm_gateway/providers/base.py`), so adding a third provider (Anthropic,
Azure OpenAI, a local vLLM server) means writing one small adapter file, not
touching routing, retry, cost, or logging code.

## Running locally

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
export OPENAI_API_KEY=sk-...      # optional, only needed for the openai provider
export GROQ_API_KEY=gsk_...       # optional, only needed for the groq provider
uv run uvicorn llm_gateway.main:create_app --factory --reload
```

The server starts even with no API keys set. Routes to providers that have no key
configured simply have no candidates and return a 502 with a clear error message
instead of a route to nowhere.

## Example request

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Say hello in five words."}]
  }' | python -m json.tool
```

Example response:

```json
{
  "model": "gpt-4o-mini",
  "provider": "openai",
  "content": "Hello, nice to meet you.",
  "usage": {
    "prompt_tokens": 14,
    "completion_tokens": 7,
    "total_tokens": 21
  },
  "cost_usd": 0.0000063,
  "latency_ms": 412.7,
  "finish_reason": "stop"
}
```

To pin a request to one provider explicitly regardless of the routing table, add a
`provider` field:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "provider": "groq", "messages": [{"role": "user", "content": "hi"}]}'
```

## Cost tracking

Every request is priced from the table in `src/llm_gateway/cost/pricing.py` and
logged with its estimated cost. Two ways to see spend:

HTTP endpoint, defaults to the last 24 hours:

```bash
curl -s "http://localhost:8000/v1/spend" | python -m json.tool
```

```json
{
  "since": "2026-07-17T20:00:00+00:00",
  "until": "2026-07-18T20:00:00+00:00",
  "rows": [
    {"provider": "openai", "model": "gpt-4o-mini", "request_count": 42, "total_cost_usd": 0.0163, "total_tokens": 58210},
    {"provider": "groq", "model": "llama-3.1-8b-instant", "request_count": 11, "total_cost_usd": 0.0004, "total_tokens": 9310}
  ],
  "total_cost_usd": 0.0167
}
```

CLI, reads the same SQLite file directly without starting a server:

```bash
uv run llm-gateway spend --hours 24
```

## Retries and fallback

Configured per deployment through `GatewayService(max_retries=..., base_delay_seconds=...)`.
The delay before retry N is `base_delay_seconds * 2**N` with random jitter in
[0.5x, 1.5x], so the default (`base_delay_seconds=0.5`, `max_retries=3`) waits
roughly 0.5s, 1s, then 2s before giving up on a provider and moving to the next
one in the routing order. Only `TransientProviderError` (429, 5xx, any transport
error) triggers a retry; `PermanentProviderError` (other 4xx, unparseable
responses) fails over to the next provider immediately since retrying it would
never succeed. Fallback only helps when the route lists more than one provider —
single-provider routes 502 after their retries are exhausted.

## Testing without API keys

The whole test suite runs offline. `src/llm_gateway/providers/fake_provider.py`
implements the same `ProviderClient` interface as the real adapters and is scripted
per test with a sequence of outcomes (a successful result, a simulated transient
failure, or a simulated permanent failure), so retry, fallback, and cost logic are
exercised without any network access or credentials. The FastAPI integration test
builds the whole app with `create_app(service=..., repository=..., providers=...)`
against an in memory SQLite database.

```bash
uv run pytest -v
uv run pytest --cov=src --cov-report=term-missing
```

## Tech stack

- Python 3.11, FastAPI, Pydantic v2 for request validation
- httpx for outbound calls to provider HTTP APIs
- SQLite (stdlib `sqlite3`) for request logging, no external database needed
- pytest, pytest-asyncio, pytest-cov for the test suite
- uv for dependency management and running the project

## What is not included

This is a portfolio scale gateway, not a production one. It does not do
authentication on incoming requests, per API key rate limiting, streaming
responses, or a multi tenant billing model. Those are the natural next additions
if this grows past a single deployment.
