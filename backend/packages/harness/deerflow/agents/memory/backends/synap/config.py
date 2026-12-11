"""Synap backend config: parses ``backend_config`` (see noop/config.py for the golden rule).

The backend receives everything through the ABC method args and this dict; it
imports nothing from deer-flow. A self-hosted Synap Core server commonly runs
without authentication over plain HTTP; a configured ``api_key`` over plain
HTTP requires the explicit ``allow_insecure_http: true`` opt-in (same posture
as the mem0 and Honcho backends).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Any
from urllib.parse import urlsplit

from pydantic import TypeAdapter, ValidationError

_RETRIEVAL_MODES = ("fast", "accurate")
_INGEST_MODES = ("fast", "long-range")
DEFAULT_LISTING_QUERY = "everything known about this user: preferences, facts, background, projects, goals"


def _mapping(value: Any, name: str) -> dict[str, Any]:
    """Narrow an operator-supplied nested value to a mapping.

    Falsy values mean "unset"; a truthy non-mapping is a config mistake and is
    named here instead of surfacing as an ``AttributeError`` later.
    """
    if not value:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Synap backend: {name} must be a mapping, got {type(value).__name__}")
    return value


def _number[T](cfg: dict[str, Any], key: str, default: T, cast: Callable[[Any], T]) -> T:
    """Narrow an operator-supplied numeric knob; falsy-empty means "unset"."""
    value = cfg.get(key, default)
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    try:
        return cast(value)
    except (TypeError, ValueError):
        raise ValueError(f"Synap backend: {key} must be a number, got {type(value).__name__}") from None


def _bool(cfg: dict[str, Any], key: str, default: bool) -> bool:
    """Narrow a boolean knob with Pydantic's vocabulary.

    ``$VAR`` substitution yields raw strings, so ``"false"`` must not read as
    truthy: for ``allow_insecure_http`` that would silently send the API key
    over plaintext HTTP.
    """
    value = cfg.get(key, default)
    if value is None:
        return default
    try:
        return TypeAdapter(bool).validate_python(value)
    except ValidationError:
        raise ValueError(f"Synap backend: {key} must be a boolean, got {type(value).__name__}") from None


def _choice(cfg: dict[str, Any], key: str, default: str, allowed: tuple[str, ...]) -> str:
    value = str(cfg.get(key) or default).strip().lower()
    if value not in allowed:
        raise ValueError(f"Synap backend: {key} must be one of {', '.join(allowed)}, got {value!r}")
    return value


@dataclass
class SynapConfig:
    base_url: str = "http://localhost:8000"
    api_key: str | None = None
    customer_id: str | None = None
    timeout_seconds: float = 10.0
    connect_timeout_seconds: float = 3.0
    message_char_limit: int = 8000
    max_injection_chars: int = 6000
    max_results: int = 20
    fact_list_limit: int = 50
    listing_query: str = DEFAULT_LISTING_QUERY
    retrieval_mode: str = "fast"
    ingest_mode: str = "long-range"
    fact_document_type: str = "ai-chat-conversation"
    create_fact_wait_seconds: float = 20.0
    create_fact_poll_seconds: float = 1.0
    allow_insecure_http: bool = False
    read_fail_closed: bool = False
    storage_path: str = ""

    def __post_init__(self) -> None:
        # A scheme-less value is not a relative address: httpx turns "localhost:8000"
        # into the bogus scheme "localhost:", so every later request would fail while
        # Gateway startup stayed green. Fail fast instead.
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Synap backend: base_url must be an absolute http:// or https:// URL")
        for name in ("timeout_seconds", "connect_timeout_seconds", "create_fact_poll_seconds"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"Synap backend: {name} must be a finite value > 0")
        if not isfinite(self.create_fact_wait_seconds) or self.create_fact_wait_seconds < 0:
            raise ValueError("Synap backend: create_fact_wait_seconds must be a finite value >= 0")
        # These feed text[:n] slices and top-k limits; n <= 0 is empty or a negative slice, not a cap.
        for name in ("message_char_limit", "max_injection_chars", "max_results", "fact_list_limit"):
            if getattr(self, name) <= 0:
                raise ValueError(f"Synap backend: {name} must be > 0")
        if not self.listing_query.strip():
            raise ValueError("Synap backend: listing_query must not be empty")

    @classmethod
    def from_backend_config(cls, backend_config: dict[str, Any] | None) -> SynapConfig:
        cfg = dict(backend_config or {})
        failure_policy = _mapping(cfg.get("failure_policy"), "failure_policy")
        base_url = str(cfg.get("base_url") or "http://localhost:8000").rstrip("/")
        api_key = cfg.get("api_key") or None
        allow_insecure = _bool(cfg, "allow_insecure_http", False)
        # Parsed scheme, not startswith("http://"): "HTTP://host" is plain HTTP too.
        if api_key and urlsplit(base_url).scheme == "http" and not allow_insecure:
            raise ValueError("Synap backend: api_key over plain http requires backend_config.allow_insecure_http: true (the key would be sent unencrypted). Use https, or set the opt-in for local development.")
        customer_id = cfg.get("customer_id")
        return cls(
            base_url=base_url,
            api_key=str(api_key) if api_key else None,
            customer_id=str(customer_id).strip() or None if customer_id else None,
            timeout_seconds=_number(cfg, "timeout_seconds", 10.0, float),
            connect_timeout_seconds=_number(cfg, "connect_timeout_seconds", 3.0, float),
            message_char_limit=_number(cfg, "message_char_limit", 8000, int),
            max_injection_chars=_number(cfg, "max_injection_chars", 6000, int),
            max_results=_number(cfg, "max_results", 20, int),
            fact_list_limit=_number(cfg, "fact_list_limit", 50, int),
            listing_query=str(cfg.get("listing_query") or DEFAULT_LISTING_QUERY),
            retrieval_mode=_choice(cfg, "retrieval_mode", "fast", _RETRIEVAL_MODES),
            ingest_mode=_choice(cfg, "ingest_mode", "long-range", _INGEST_MODES),
            fact_document_type=str(cfg.get("fact_document_type") or "ai-chat-conversation"),
            create_fact_wait_seconds=_number(cfg, "create_fact_wait_seconds", 20.0, float),
            create_fact_poll_seconds=_number(cfg, "create_fact_poll_seconds", 1.0, float),
            allow_insecure_http=allow_insecure,
            read_fail_closed=str(failure_policy.get("read", "")).lower() == "fail_closed",
            storage_path=str(cfg.get("storage_path") or ""),
        )
