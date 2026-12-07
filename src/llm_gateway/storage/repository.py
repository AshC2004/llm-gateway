"""Persistence for request logs, backed by SQLite.

Database calls are wrapped with `asyncio.to_thread` so the synchronous
sqlite3 driver never blocks the FastAPI event loop.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading

from llm_gateway.storage.models import RequestLogEntry, SpendSummaryRow


class RequestLogRepository:
    """Reads and writes rows in the request_logs table."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        # One connection is shared across asyncio.to_thread workers; serialize
        # access so transactions cannot interleave.
        self._lock = threading.Lock()

    async def log_request(self, entry: RequestLogEntry) -> None:
        await asyncio.to_thread(self._insert, entry)

    def _insert(self, entry: RequestLogEntry) -> None:
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO request_logs (
                    timestamp, provider, model, status, latency_ms,
                    prompt_tokens, completion_tokens, total_tokens,
                    cost_usd, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.timestamp,
                    entry.provider,
                    entry.model,
                    entry.status,
                    entry.latency_ms,
                    entry.prompt_tokens,
                    entry.completion_tokens,
                    entry.total_tokens,
                    entry.cost_usd,
                    entry.error_message,
                ),
            )
            self._connection.commit()

    async def summarize_spend(
        self, since_iso: str, until_iso: str
    ) -> list[SpendSummaryRow]:
        return await asyncio.to_thread(self._summarize, since_iso, until_iso)

    def _summarize(self, since_iso: str, until_iso: str) -> list[SpendSummaryRow]:
        with self._lock:
            cursor = self._connection.execute(
                """
                SELECT provider, model, COUNT(*) AS request_count,
                       SUM(cost_usd) AS total_cost_usd, SUM(total_tokens) AS total_tokens
                FROM request_logs
                WHERE status = 'success' AND timestamp BETWEEN ? AND ?
                GROUP BY provider, model
                ORDER BY total_cost_usd DESC
                """,
                (since_iso, until_iso),
            )
            rows = cursor.fetchall()
        return [
            SpendSummaryRow(
                provider=row["provider"],
                model=row["model"],
                request_count=row["request_count"],
                total_cost_usd=row["total_cost_usd"] or 0.0,
                total_tokens=row["total_tokens"] or 0,
            )
            for row in rows
        ]
