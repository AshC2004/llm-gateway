"""Exception hierarchy raised by provider clients.

Transient errors are safe to retry (rate limits, timeouts, server errors).
Permanent errors indicate the request itself is invalid and retrying will
never help (bad request, auth failure, unknown model).
"""


class ProviderError(Exception):
    """Base class for all errors raised by a provider client."""


class TransientProviderError(ProviderError):
    """A retryable failure, for example HTTP 429 or 5xx, or a timeout."""


class PermanentProviderError(ProviderError):
    """A non retryable failure, for example HTTP 400 or 401."""
