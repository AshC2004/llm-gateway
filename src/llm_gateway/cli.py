"""Command line entry point for llm-gateway.

Two subcommands are provided: `serve`, which runs the HTTP API with
uvicorn, and `spend`, which prints a cost summary for a time window read
straight out of the SQLite log without starting a server.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime, timedelta

from llm_gateway.config import Settings
from llm_gateway.storage.db import get_connection, initialize_schema
from llm_gateway.storage.repository import RequestLogRepository


def _run_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("llm_gateway.main:create_app", factory=True, host=args.host, port=args.port)


def _run_spend(args: argparse.Namespace) -> None:
    settings = Settings.from_env()
    connection = get_connection(settings.db_path)
    initialize_schema(connection)
    repository = RequestLogRepository(connection)

    until = datetime.now(UTC)
    since = until - timedelta(hours=args.hours)

    rows = asyncio.run(
        repository.summarize_spend(since.isoformat(), until.isoformat())
    )

    print(f"Spend summary from {since.isoformat()} to {until.isoformat()}")
    if not rows:
        print("No successful requests were logged in this window.")
        return

    print(f"{'provider':<10} {'model':<28} {'requests':>8} {'tokens':>10} {'cost usd':>10}")
    total = 0.0
    for row in rows:
        print(
            f"{row.provider:<10} {row.model:<28} {row.request_count:>8} "
            f"{row.total_tokens:>10} {row.total_cost_usd:>10.4f}"
        )
        total += row.total_cost_usd
    print(f"\ntotal cost: ${total:.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-gateway")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="run the HTTP API server")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.set_defaults(func=_run_serve)

    spend_parser = subparsers.add_parser("spend", help="summarize spend over a window")
    spend_parser.add_argument(
        "--hours", type=float, default=24.0, help="how many hours back to summarize"
    )
    spend_parser.set_defaults(func=_run_spend)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
