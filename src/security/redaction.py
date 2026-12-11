"""Secret stripping and sanitization utilities (Rule 3).

Strips API keys, tokens, credentials in URLs, headers, exceptions, and nested
payloads before anything is logged, persisted to Hopsworks, or rendered on the
public dashboard.
"""

from __future__ import annotations

import os
import re
from typing import Any, Iterable
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

REDACTED = "[REDACTED]"

# Environment variable names that hold secrets (explicit + suffix match).
KNOWN_SECRET_ENV_VARS: tuple[str, ...] = (
    "OPENWEATHER_API_KEY",
    "AQICN_API_KEY",
    "HOPSWORKS_API_KEY",
    "GROQ_API_KEY",
    "GITHUB_PAT",
)

_SECRET_ENV_NAME_RE = re.compile(
    r"(?:API_KEY|APIKEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY|_PAT)$",
    re.IGNORECASE,
)

# Dummy placeholders from .env.example that are NOT real secrets.
_PLACEHOLDER_RE = re.compile(r"^your_[a-z0-9_]+_here$", re.IGNORECASE)

# Sensitive query/field keys in URLs and dictionaries.
SENSITIVE_PARAM_NAMES: frozenset[str] = frozenset(
    {
        "appid",
        "token",
        "api_key",
        "apikey",
        "api-key",
        "key",
        "access_token",
        "refresh_token",
        "secret",
        "client_secret",
        "password",
        "passwd",
        "pat",
        "auth",
        "authorization",
        "hopsworks_api_key",
        "groq_api_key",
        "openweather_api_key",
        "aqicn_api_key",
        "github_pat",
    }
)

# Regex fallback for query params inside arbitrary prose, logs, or malformed URLs.
_QUERY_SECRET_RE = re.compile(
    r"((?:[?&]|^|\b)(?:appid|token|api[_-]?key|access_token|client_secret|password|secret)=)"
    r"([^&\s\"'<>]+)",
    re.IGNORECASE,
)

# Authorization / Bearer header values.
_AUTH_HEADER_RE = re.compile(
    r"(\b(?:Authorization|X-API-Key)\s*[:=]\s*(?:Bearer|Basic|ApiKey|Token)?\s*)"
    r"([A-Za-z0-9._~+/=-]{6,})",
    re.IGNORECASE,
)
_BEARER_INLINE_RE = re.compile(
    r"(\bBearer\s+)([A-Za-z0-9._~+/=-]{8,})",
    re.IGNORECASE,
)

# Well-known provider token prefixes (Groq, GitHub classic/fine-grained, OpenAI-style, PEM).
_PROVIDER_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bgsk_[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bgho_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
    ),
)

_MIN_SECRET_LEN = 6


def _is_real_secret_candidate(value: str) -> bool:
    """Return True if value looks like an actual secret rather than a dummy placeholder."""
    cleaned = value.strip()
    if len(cleaned) < _MIN_SECRET_LEN:
        return False
    if cleaned == REDACTED:
        return False
    if _PLACEHOLDER_RE.match(cleaned):
        return False
    if cleaned.lower() in {"dummy", "changeme", "placeholder", "none", "null", "false"}:
        return False
    return True


def collect_env_secrets(extra_secrets: Iterable[str] | None = None) -> list[str]:
    """Collect active secret values (raw + URL-encoded) sorted longest-first."""
    candidates: set[str] = set()

    for name, val in os.environ.items():
        if not val:
            continue
        if name in KNOWN_SECRET_ENV_VARS or _SECRET_ENV_NAME_RE.search(name):
            if _is_real_secret_candidate(val):
                candidates.add(val.strip())

    if extra_secrets:
        for item in extra_secrets:
            if isinstance(item, str) and _is_real_secret_candidate(item):
                candidates.add(item.strip())

    expanded: set[str] = set()
    for secret in candidates:
        expanded.add(secret)
        encoded = quote(secret, safe="")
        if len(encoded) >= _MIN_SECRET_LEN:
            expanded.add(encoded)

    # Replace longest secrets first so substrings do not leave trailing fragments.
    return sorted(expanded, key=len, reverse=True)


def redact_url(url: str | None, extra_secrets: Iterable[str] | None = None) -> str:
    """Strip sensitive query parameters, userinfo credentials, and known secrets from a URL."""
    if url is None:
        return ""
    if not isinstance(url, str) or not url:
        return str(url) if url is not None else ""

    result = url
    try:
        parts = urlsplit(result)
        if parts.scheme or parts.netloc or "?" in result:
            # Strip user:pass@host if present.
            netloc = parts.netloc
            if "@" in netloc:
                _, hostpart = netloc.rsplit("@", 1)
                netloc = f"{REDACTED}@{hostpart}"

            query_items = parse_qsl(parts.query, keep_blank_values=True)
            if query_items:
                sanitized_pairs = [
                    (
                        k,
                        REDACTED
                        if k.strip().lower() in SENSITIVE_PARAM_NAMES
                        else v,
                    )
                    for k, v in query_items
                ]
                # Preserve readable [REDACTED] instead of percent-encoding brackets.
                new_query = urlencode(sanitized_pairs).replace(
                    "%5BREDACTED%5D", REDACTED
                )
            else:
                new_query = parts.query

            result = urlunsplit((parts.scheme, netloc, parts.path, new_query, parts.fragment))
    except ValueError:
        # Malformed URL (e.g. invalid IPv6 brackets): fall through to regex scrubbing.
        pass

    return redact_text(result, extra_secrets=extra_secrets)


def redact_text(text: str | None, extra_secrets: Iterable[str] | None = None) -> str:
    """Scrub URL credentials, auth headers, token prefixes, and known secret values from text."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return ""

    sanitized = text

    # 1. Exact raw & URL-encoded environment secrets.
    for secret in collect_env_secrets(extra_secrets=extra_secrets):
        if secret in sanitized:
            sanitized = sanitized.replace(secret, REDACTED)

    # 2. Query-string credentials in inline URLs or malformed URL fragments.
    sanitized = _QUERY_SECRET_RE.sub(rf"\1{REDACTED}", sanitized)

    # 3. Authorization / Bearer headers.
    sanitized = _AUTH_HEADER_RE.sub(rf"\1{REDACTED}", sanitized)
    sanitized = _BEARER_INLINE_RE.sub(rf"\1{REDACTED}", sanitized)

    # 4. Known provider token patterns & PEM private keys.
    for pattern in _PROVIDER_TOKEN_PATTERNS:
        sanitized = pattern.sub(REDACTED, sanitized)

    return sanitized


def redact_exception(
    exc: BaseException, extra_secrets: Iterable[str] | None = None
) -> str:
    """Return a sanitized string representation of an exception safe for logs and UI."""
    raw = f"{type(exc).__name__}: {exc}"
    return redact_text(raw, extra_secrets=extra_secrets)


def redact_payload(obj: Any, extra_secrets: Iterable[str] | None = None) -> Any:
    """Recursively sanitize strings and sensitive keys in dicts/lists/tuples for logging."""
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return redact_text(obj, extra_secrets=extra_secrets)
    if isinstance(obj, dict):
        cleaned: dict[Any, Any] = {}
        for k, v in obj.items():
            key_str = str(k).strip().lower()
            if key_str in SENSITIVE_PARAM_NAMES:
                cleaned[k] = REDACTED if v not in (None, "") else v
            else:
                cleaned[k] = redact_payload(v, extra_secrets=extra_secrets)
        return cleaned
    if isinstance(obj, list):
        return [redact_payload(item, extra_secrets=extra_secrets) for item in obj]
    if isinstance(obj, tuple):
        return tuple(redact_payload(item, extra_secrets=extra_secrets) for item in obj)
    if isinstance(obj, BaseException):
        return redact_exception(obj, extra_secrets=extra_secrets)
    return redact_text(str(obj), extra_secrets=extra_secrets)
