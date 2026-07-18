"""Routing of a chat request to an ordered list of candidate providers.

Three strategies are combined in one small piece of logic:

- Explicit mapping: the client can pin a request to one provider with the
  `provider` field, which is tried first.
- Round robin: when a model route lists more than one provider, each call
  rotates the starting point so load is spread across them over time.
- Fallback on error: whichever providers are not chosen first still make up
  the rest of the candidate order, so the gateway service can fall through
  to them if earlier candidates fail.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from llm_gateway.gateway.models import UnknownModelError


@dataclass(frozen=True)
class ModelRoute:
    """The ordered set of providers eligible to serve a given model."""

    model: str
    providers: tuple[str, ...]


class Router:
    """Resolves a model (and optional explicit provider) to a try order."""

    def __init__(self, routes: dict[str, ModelRoute]) -> None:
        self._routes = routes
        self._round_robin_counters: dict[str, int] = defaultdict(int)

    def resolve_order(self, model: str, explicit_provider: str | None) -> list[str]:
        """Return providers in the order they should be attempted."""
        route = self._routes.get(model)

        if explicit_provider is not None:
            order = [explicit_provider]
            if route is not None:
                order.extend(p for p in route.providers if p != explicit_provider)
            return order

        if route is None:
            raise UnknownModelError(model)

        return self._rotate(route)

    def _rotate(self, route: ModelRoute) -> list[str]:
        providers = list(route.providers)
        if len(providers) <= 1:
            return providers
        start = self._round_robin_counters[route.model] % len(providers)
        self._round_robin_counters[route.model] += 1
        return providers[start:] + providers[:start]
