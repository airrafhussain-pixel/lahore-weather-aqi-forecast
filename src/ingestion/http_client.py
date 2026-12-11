"""Resilient, secret-redacting HTTP JSON client for external data APIs (Rule 3, Rule 5)."""

from __future__ import annotations

import time
from typing import Any, Callable, Iterable

import requests

from src.security.redaction import redact_exception, redact_text, redact_url

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_AUTH_STATUS_CODES: frozenset[int] = frozenset({401, 403})


class IngestionAPIError(RuntimeError):
    """Sanitized error raised when an external API call fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        extra_secrets: Iterable[str] | None = None,
    ) -> None:
        sanitized = redact_text(message, extra_secrets=extra_secrets)
        super().__init__(sanitized)
        self.status_code = status_code


class AuthenticationAPIError(IngestionAPIError):
    """Sanitized fail-fast error raised when an API key is missing, invalid, or unauthorized."""


def _build_safe_url(url: str, params: dict[str, Any] | None, secrets: list[str]) -> str:
    """Format and redact a URL + query params for safe error messages."""
    req = requests.Request("GET", url, params=params or {}).prepare()
    prepared_url = req.url or url
    return redact_url(prepared_url, extra_secrets=secrets)


def fetch_json(
    url: str,
    params: dict[str, Any] | None = None,
    *,
    session: requests.Session | None = None,
    timeout_seconds: float = 15.0,
    max_retries: int = 3,
    backoff_seconds: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    extra_secrets: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Perform a GET request returning a validated JSON object with retries and redaction.

    - Retries transient 429, 5xx, timeout, and connection failures up to `max_retries`.
    - Fails immediately without retrying on 401/403 authentication errors or other 4xx errors.
    - Strips all credentials from URLs, response snippets, and raised exceptions.
    """
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")

    secrets_list = [s for s in (extra_secrets or ()) if isinstance(s, str) and s]
    safe_url = _build_safe_url(url, params, secrets_list)
    http = session if session is not None else requests.Session()
    close_after = session is None

    last_error_msg = f"GET {safe_url} failed"
    last_status: int | None = None

    try:
        for attempt in range(max_retries):
            try:
                response = http.get(url, params=params, timeout=timeout_seconds)
            except requests.Timeout as exc:
                last_error_msg = (
                    f"Timeout calling {safe_url} (attempt {attempt + 1}/{max_retries}): "
                    f"{redact_exception(exc, extra_secrets=secrets_list)}"
                )
                if attempt + 1 < max_retries:
                    sleep_fn(backoff_seconds * (2**attempt))
                    continue
                raise IngestionAPIError(
                    last_error_msg, extra_secrets=secrets_list
                ) from None
            except requests.RequestException as exc:
                last_error_msg = (
                    f"Network error calling {safe_url} (attempt {attempt + 1}/{max_retries}): "
                    f"{redact_exception(exc, extra_secrets=secrets_list)}"
                )
                if attempt + 1 < max_retries:
                    sleep_fn(backoff_seconds * (2**attempt))
                    continue
                raise IngestionAPIError(
                    last_error_msg, extra_secrets=secrets_list
                ) from None

            status = response.status_code
            last_status = status

            if status in _AUTH_STATUS_CODES:
                snippet = redact_text(
                    (response.text or "")[:200], extra_secrets=secrets_list
                )
                raise AuthenticationAPIError(
                    f"Authentication failed (HTTP {status}) for {safe_url}: {snippet}",
                    status_code=status,
                    extra_secrets=secrets_list,
                )

            if status in _RETRYABLE_STATUS_CODES:
                snippet = redact_text(
                    (response.text or "")[:200], extra_secrets=secrets_list
                )
                last_error_msg = (
                    f"Transient HTTP {status} from {safe_url} "
                    f"(attempt {attempt + 1}/{max_retries}): {snippet}"
                )
                if attempt + 1 < max_retries:
                    sleep_fn(backoff_seconds * (2**attempt))
                    continue
                raise IngestionAPIError(
                    last_error_msg,
                    status_code=status,
                    extra_secrets=secrets_list,
                )

            if status < 200 or status >= 300:
                snippet = redact_text(
                    (response.text or "")[:200], extra_secrets=secrets_list
                )
                raise IngestionAPIError(
                    f"HTTP {status} error from {safe_url}: {snippet}",
                    status_code=status,
                    extra_secrets=secrets_list,
                )

            raw_text = (response.text or "").strip()
            if not raw_text:
                raise IngestionAPIError(
                    f"Empty response body from {safe_url}",
                    status_code=status,
                    extra_secrets=secrets_list,
                )

            try:
                payload = response.json()
            except ValueError:
                snippet = redact_text(raw_text[:200], extra_secrets=secrets_list)
                raise IngestionAPIError(
                    f"Malformed JSON from {safe_url}: {snippet}",
                    status_code=status,
                    extra_secrets=secrets_list,
                ) from None

            if not isinstance(payload, dict):
                raise IngestionAPIError(
                    f"Expected JSON object from {safe_url}, got {type(payload).__name__}",
                    status_code=status,
                    extra_secrets=secrets_list,
                )

            return payload

        raise IngestionAPIError(
            last_error_msg, status_code=last_status, extra_secrets=secrets_list
        )
    finally:
        if close_after:
            http.close()
