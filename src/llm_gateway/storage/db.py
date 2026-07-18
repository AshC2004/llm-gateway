"""SQLite connection and schema management."""

from __future__ import annotations

import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS request_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS idx_request_logs_timestamp ON request_logs (timestamp);
"""


def get_connection(db_path: str) -> sqlite3.Connection:
    """Open a SQLite connection usable from any thread.

    FastAPI may serve a request on a worker thread distinct from the one
    that created the connection, and the CLI opens its own short lived
    connection, so `check_same_thread` is disabled deliberately here.
    """
    connection = sqlite3.connect(db_path, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_schema(connection: sqlite3.Connection) -> None:
    """Create the request_logs table if it does not already exist."""
    connection.executescript(SCHEMA)
    connection.commit()
