"""Synap memory backend: long-term memory via Synap Cloud or a self-hosted Synap Core server.

Synap extracts memories from conversations on its own server (the ingestion
pipeline calls its own models), so this backend makes **no LLM calls** and
``add()`` is a cheap HTTP write.

Identity: DeerFlow's ``user_id`` is sent as Synap's ``user_id``. Synap's scope
hierarchy is client > customer > user; ``conversation_id`` is not a tier, and
neither is a DeerFlow ``thread_id`` or ``agent_name``. The thread id travels as
write metadata only, and ``agent_name`` buckets are not isolated (so
``supports_agent_scoped_management`` stays False and the gateway answers a
scoped management call with 501). On a Synap instance that requires a customer
id (a B2B instance), set ``backend_config.customer_id``. A missing user id fails
closed: the call is a no-op or an empty read, never a shared fallback.

Ownership: Synap's ``GET/PATCH/DELETE /api/v1/memories/{id}`` routes are scoped
to the API client, not to a user. This backend therefore only mutates ids it has
itself seen served to the same user (via ``get_memory``, ``search``,
``get_context`` or ``create_fact``) and re-lists once before refusing, so one
DeerFlow user cannot edit another user's memory by id.

Portability golden rule: the only ``from deerflow`` import is the contract line
below. Everything else arrives via ``backend_config``.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, ClassVar, Literal

from pydantic import PrivateAttr

# ABC contract -- the ONE allowed `from deerflow` import in this backend folder.
from deerflow.agents.memory.manager import MemoryManager, MemoryManagerError, MemoryReadError

from .client import SynapClient, SynapRequestError
from .config import SynapConfig

logger = logging.getLogger(__name__)

_UTC_NOW_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_MAX_TRACKED_THREADS = 256
_MAX_FINGERPRINTS_PER_THREAD = 2000
_MAX_TRACKED_USERS = 512
_MAX_IDS_PER_USER = 5000
_MAX_QUERY_CHARS = 1000

# Synap serves context in typed lists; DeerFlow facts carry one category string.
_CATEGORY_BY_BUCKET = {
    "facts": "knowledge",
    "preferences": "preference",
    "episodes": "context",
    "emotions": "context",
    "temporal_events": "context",
}
_BUCKET_ORDER = ("preferences", "facts", "episodes", "temporal_events", "emotions")
_BUCKET_TITLES = {
    "preferences": "Preferences",
    "facts": "Facts",
    "episodes": "Episodes",
    "temporal_events": "Events",
    "emotions": "Emotions",
}
_TERMINAL_OK = {"completed", "partial_success"}


def _now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).strftime(_UTC_NOW_FORMAT)


def _content_to_text(content: Any) -> str:
    """Normalize LangChain message content (str or content-block list) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return str(content or "")


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def _confidence(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.5
    if number != number:  # NaN
        return 0.5
    return min(1.0, max(0.0, number))


def _iter_items(context: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Flatten a fetch ``context`` into ``(bucket, item)`` pairs, deduplicated by id.

    Handles the default by-type shape and the ranked shape (one ``items`` list).
    """
    seen: set[str] = set()
    out: list[tuple[str, dict[str, Any]]] = []

    def take(bucket: str, item: Any) -> None:
        if not isinstance(item, dict):
            return
        item_id = item.get("id")
        content = item.get("content")
        if not isinstance(item_id, str) or not item_id or not isinstance(content, str) or not content.strip():
            return
        if item_id in seen:
            return
        seen.add(item_id)
        out.append((bucket, item))

    ranked = context.get("items")
    if isinstance(ranked, list):
        for item in ranked:
            bucket = item.get("category") if isinstance(item, dict) else None
            take(bucket if bucket in _CATEGORY_BY_BUCKET else "facts", item)
    for bucket in _BUCKET_ORDER:
        entries = context.get(bucket)
        if isinstance(entries, list):
            for item in entries:
                take(bucket, item)
    return out


def _to_fact(bucket: str, item: dict[str, Any]) -> dict[str, Any]:
    stamp = item.get("said_at") or item.get("event_date") or ""
    return {
        "id": item["id"],
        "content": _one_line(item["content"]),
        "category": _CATEGORY_BY_BUCKET.get(bucket, "context"),
        "confidence": _confidence(item.get("confidence")),
        "createdAt": str(stamp),
        "source": "synap",
    }


class SynapMemoryManager(MemoryManager):
    """MemoryManager backed by Synap Cloud or a self-hosted Synap Core server."""

    _config: SynapConfig = PrivateAttr(default=None)
    _client: Any = PrivateAttr(default=None)
    _should_keep_hidden_message: Any = PrivateAttr(default=None)
    _lock: Any = PrivateAttr(default=None)
    _sent: Any = PrivateAttr(default=None)
    _known_ids: Any = PrivateAttr(default=None)

    # search() is overridden below; the base-class invariant requires the flag to match.
    supports_search: ClassVar[bool] = True

    def model_post_init(self, __context: Any) -> None:
        self._config = SynapConfig.from_backend_config(self.backend_config)
        self._client = SynapClient(self._config)
        self._lock = threading.Lock()
        # (user_id, thread_id) -> fingerprints of messages already written, bounded LRU.
        self._sent = OrderedDict()
        # user_id -> ids Synap served to that user, bounded LRU; the ownership gate for edits.
        self._known_ids = OrderedDict()

    @classmethod
    def from_config(
        cls,
        backend_config: dict[str, Any] | None = None,
        *,
        mode: Literal["middleware", "tool"] = "middleware",
        **host_hooks: Any,
    ) -> SynapMemoryManager:
        """Config errors (bad URL, insecure key) raise here: fail fast at startup.

        Connectivity is deliberately NOT probed: a temporarily unreachable Synap
        server must not block Gateway startup; reads degrade per ``failure_policy.read``.
        """
        manager = cls(backend_config=backend_config, mode=mode)
        hidden_filter = host_hooks.get("should_keep_hidden_message")
        manager._should_keep_hidden_message = hidden_filter if callable(hidden_filter) else None
        return manager

    @classmethod
    def read_failures_are_fatal_for_config(cls, backend_config: dict[str, Any] | None) -> bool:
        return SynapConfig.from_backend_config(backend_config).read_fail_closed

    # ── recall policy gate ───────────────────────────────────────────────
    def _read_or_fallback(self, fallback: Any, fn: Any) -> Any:
        """Single ``failure_policy.read`` gate for every recall path.

        Fail-open (default) logs and returns ``fallback``; ``fail_closed`` wraps
        into ``MemoryReadError``. The broad ``except Exception`` is the
        containment boundary: no client exception may escape into
        ``MemoryMiddleware.after_agent`` and break an agent turn.
        """
        try:
            return fn()
        except MemoryManagerError:
            raise
        except Exception as exc:
            if self._config.read_fail_closed:
                raise MemoryReadError(f"synap memory recall failed: {exc}") from exc
            logger.warning("synap memory: recall failed (fail-open): %s", exc)
            return fallback

    # ── ownership registry ───────────────────────────────────────────────
    def _remember(self, user_id: str, ids: list[str]) -> None:
        with self._lock:
            known = self._known_ids.get(user_id)
            if known is None:
                known = set()
                self._known_ids[user_id] = known
            self._known_ids.move_to_end(user_id)
            known.update(ids)
            if len(known) > _MAX_IDS_PER_USER:
                # Keep the registry bounded; an evicted id is re-proven by a re-list.
                known.clear()
                known.update(ids)
            while len(self._known_ids) > _MAX_TRACKED_USERS:
                self._known_ids.popitem(last=False)

    def _forget(self, user_id: str, fact_id: str) -> None:
        with self._lock:
            known = self._known_ids.get(user_id)
            if known is not None:
                known.discard(fact_id)

    def _owns(self, user_id: str, fact_id: str) -> bool:
        with self._lock:
            return fact_id in self._known_ids.get(user_id, ())

    def _require_owned(self, user_id: str, fact_id: str) -> None:
        if self._owns(user_id, fact_id):
            return
        self._list_facts(user_id)  # registers whatever Synap serves this user
        if not self._owns(user_id, fact_id):
            raise KeyError(fact_id)

    # ── reads ────────────────────────────────────────────────────────────
    def _fetch_items(self, user_id: str, query: str, limit: int) -> list[tuple[str, dict[str, Any]]]:
        context = self._client.fetch_user_context(
            user_id=user_id,
            customer_id=self._config.customer_id,
            queries=[query],
            max_results=limit,
            mode=self._config.retrieval_mode,
        )
        items = _iter_items(context)
        self._remember(user_id, [item["id"] for _, item in items])
        return items

    def _list_facts(self, user_id: str) -> list[dict[str, Any]]:
        items = self._fetch_items(user_id, self._config.listing_query, self._config.fact_list_limit)
        return [_to_fact(bucket, item) for bucket, item in items][: self._config.fact_list_limit]

    def _memory_doc(self, facts: list[dict[str, Any]]) -> dict[str, Any]:
        # lastUpdated must never be empty: the frontend date formatter throws on "".
        return {"version": "1.0", "lastUpdated": _now_iso(), "user": {}, "history": {}, "facts": facts}

    def _truncate_lines(self, lines: list[str]) -> str:
        limit = self._config.max_injection_chars
        out: list[str] = []
        used = 0
        for line in lines:
            cost = len(line) + 1
            if used + cost > limit:
                break
            out.append(line)
            used += cost
        text = "\n".join(out).strip()
        return text[:limit]

    def get_context(
        self,
        user_id: str | None,
        *,
        agent_name: str | None = None,
        thread_id: str | None = None,
        query: str | None = None,
    ) -> str:
        if not user_id:
            return ""
        search_text = (query or "").strip()[:_MAX_QUERY_CHARS] or self._config.listing_query
        items = self._read_or_fallback([], lambda: self._fetch_items(user_id, search_text, self._config.max_results))
        by_bucket: dict[str, list[str]] = {}
        for bucket, item in items:
            by_bucket.setdefault(bucket, []).append(f"- {_one_line(item['content'])}")
        lines: list[str] = []
        for bucket in _BUCKET_ORDER:
            if by_bucket.get(bucket):
                lines.append(f"{_BUCKET_TITLES[bucket]}:")
                lines.extend(by_bucket[bucket])
        return self._truncate_lines(lines)

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        user_id: str | None = None,
        agent_name: str | None = None,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """Semantic search over the user's Synap memories.

        ``category`` filters BEFORE the ``top_k`` slice (base-class contract), so
        the fetch asks for a wider window when a category is given. Categories are
        DeerFlow's names: preference, knowledge, context.
        """
        if not user_id or top_k <= 0 or not query.strip():
            return []
        window = max(top_k * 4, 20) if category else top_k
        items = self._read_or_fallback([], lambda: self._fetch_items(user_id, query.strip()[:_MAX_QUERY_CHARS], window))
        facts = [_to_fact(bucket, item) for bucket, item in items]
        if category:
            facts = [fact for fact in facts if fact["category"] == category]
        return facts[:top_k]

    def get_memory(self, *, user_id: str | None = None, agent_name: str | None = None) -> dict[str, Any]:
        """The user's memories as a DeerMem-shape document.

        A ranked top-``fact_list_limit`` window for ``listing_query``, not an
        exhaustive dump: Synap's SDK routes have no list-all call.
        """
        if not user_id:
            return self._memory_doc([])
        facts = self._read_or_fallback([], lambda: self._list_facts(user_id))
        return self._memory_doc(facts)

    def export_memory(self, *, user_id: str | None = None, agent_name: str | None = None) -> dict[str, Any]:
        return self.get_memory(user_id=user_id, agent_name=agent_name)

    def reload_memory(self, *, user_id: str | None = None, agent_name: str | None = None) -> dict[str, Any]:
        """Drop the ownership cache and re-read from Synap (the settings page reload button)."""
        if user_id:
            with self._lock:
                self._known_ids.pop(user_id, None)
        return self.get_memory(user_id=user_id, agent_name=agent_name)

    # ── writes ───────────────────────────────────────────────────────────
    def add(
        self,
        thread_id: str,
        messages: list[Any],
        *,
        agent_name: str | None = None,
        user_id: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        if not user_id:
            logger.debug("synap memory: no resolvable user for thread %s; skipping write", thread_id)
            return
        lines: list[str] = []
        fingerprints: list[str] = []
        key = (user_id, thread_id)
        with self._lock:
            already = set(self._sent.get(key, ()))
        for message in messages or []:
            msg_type = getattr(message, "type", None)
            if msg_type not in ("human", "ai", "AIMessageChunk"):
                continue
            if msg_type == "human":
                additional_kwargs = getattr(message, "additional_kwargs", {}) or {}
                keep_hidden = self._should_keep_hidden_message
                if additional_kwargs.get("hide_from_ui"):
                    try:
                        if keep_hidden is None or not keep_hidden(additional_kwargs):
                            continue
                    except Exception:
                        logger.warning("synap memory: hidden message filter failed; skipping hidden message")
                        continue
            text = _content_to_text(getattr(message, "content", "")).strip()
            if not text:
                continue
            role = "User" if msg_type == "human" else "Assistant"
            # DeerFlow hands over the whole thread every turn; only unsent messages go out.
            raw = json.dumps([role, getattr(message, "id", None), text], ensure_ascii=True)
            fingerprint = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            if fingerprint in already or fingerprint in fingerprints:
                continue
            fingerprints.append(fingerprint)
            lines.append(f"{role}: {text[: self._config.message_char_limit]}")
        if not lines:
            return
        metadata: dict[str, Any] = {"source": "deerflow", "deerflow_thread_id": thread_id}
        if agent_name:
            metadata["deerflow_agent"] = agent_name
        try:
            self._client.create_memory(
                "\n".join(lines),
                user_id=user_id,
                customer_id=self._config.customer_id,
                document_type="ai-chat-conversation",
                mode=self._config.ingest_mode,
                metadata=metadata,
            )
        except MemoryManagerError:
            raise
        except Exception as exc:
            # Not marked as sent, so the next turn retries these messages.
            logger.warning("synap memory: write failed for thread %s: %s", thread_id, exc)
            return
        with self._lock:
            sent = self._sent.get(key)
            if sent is None:
                sent = set()
                self._sent[key] = sent
            self._sent.move_to_end(key)
            sent.update(fingerprints)
            if len(sent) > _MAX_FINGERPRINTS_PER_THREAD:
                sent.clear()
                sent.update(fingerprints)
            while len(self._sent) > _MAX_TRACKED_THREADS:
                self._sent.popitem(last=False)

    def _wait_for_memory_id(self, ingestion_id: str) -> str:
        """Poll an ingestion until it names a memory. Synap extracts asynchronously, so the id cannot exist earlier."""
        deadline = time.monotonic() + self._config.create_fact_wait_seconds
        while True:
            status = self._client.ingestion_status(ingestion_id)
            state = str(status.get("status", "")).lower()
            ids = [mid for mid in status.get("memory_ids") or [] if isinstance(mid, str) and mid]
            if state in _TERMINAL_OK:
                if ids:
                    return ids[0]
                raise ValueError("Synap stored no memory from this text; state the fact as a full sentence about the user")
            if state == "failed":
                raise ValueError(f"Synap could not store this fact: {status.get('error_message') or 'ingestion failed'}")
            if time.monotonic() >= deadline:
                raise MemoryManagerError(f"Synap is still processing this fact (ingestion {ingestion_id}); it will appear once extraction finishes")
            time.sleep(self._config.create_fact_poll_seconds)

    def create_fact(
        self,
        content: str,
        category: str = "context",
        confidence: float = 0.5,
        *,
        agent_name: str | None = None,
        user_id: str | None = None,
    ) -> tuple[dict[str, Any], str | None]:
        """Store one fact through Synap's ingestion pipeline.

        Synap decides what is stored: the text is extracted, so the saved memory
        may be reworded, and ``category`` / ``confidence`` are assigned by Synap
        (the API cannot set them). The call waits up to ``create_fact_wait_seconds``
        for the new memory id.
        """
        if not user_id:
            raise ValueError("Synap memory needs a user id to store a fact")
        text = (content or "").strip()
        if not text:
            raise ValueError("Memory fact content cannot be empty")
        created = self._client.create_memory(
            text[: self._config.message_char_limit],
            user_id=user_id,
            customer_id=self._config.customer_id,
            document_type=self._config.fact_document_type,
            mode=self._config.ingest_mode,
            metadata={"source": "deerflow", "deerflow_origin": "create_fact", **({"deerflow_agent": agent_name} if agent_name else {})},
        )
        fact_id = self._wait_for_memory_id(str(created["ingestion_id"]))
        self._remember(user_id, [fact_id])
        return self._doc_with(user_id, fact_id), fact_id

    def update_fact(
        self,
        fact_id: str,
        content: str | None = None,
        category: str | None = None,
        confidence: float | None = None,
        *,
        agent_name: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Replace a memory's text. Synap's PATCH changes content only, so a
        ``category`` or ``confidence`` change is not applied; the returned
        document shows the values Synap actually holds."""
        if not user_id:
            raise ValueError("Synap memory needs a user id to edit a fact")
        text = (content or "").strip()
        if not text:
            raise ValueError("Synap memories can only be edited by content, and the content cannot be empty")
        self._require_owned(user_id, fact_id)
        try:
            self._client.update_memory(fact_id, text[: self._config.message_char_limit])
        except SynapRequestError as exc:
            if exc.status_code == 404:
                self._forget(user_id, fact_id)
                raise KeyError(fact_id) from exc
            raise
        return self._doc_with(user_id, fact_id)

    def delete_fact(
        self,
        fact_id: str,
        *,
        agent_name: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        if not user_id:
            raise ValueError("Synap memory needs a user id to delete a fact")
        self._require_owned(user_id, fact_id)
        try:
            self._client.delete_memory(fact_id, user_id=user_id, customer_id=self._config.customer_id)
        except SynapRequestError as exc:
            if exc.status_code == 404:
                self._forget(user_id, fact_id)
                raise KeyError(fact_id) from exc
            raise
        self._forget(user_id, fact_id)
        facts = self._read_or_fallback([], lambda: self._list_facts(user_id))
        # The search index may lag a delete; never show the id that was just removed.
        return self._memory_doc([fact for fact in facts if fact["id"] != fact_id])

    def _doc_with(self, user_id: str, fact_id: str) -> dict[str, Any]:
        """The user's listing, with ``fact_id`` read straight from Synap so a fresh write shows before the index catches up."""
        facts = self._read_or_fallback([], lambda: self._list_facts(user_id))
        facts = [fact for fact in facts if fact["id"] != fact_id]
        try:
            record = self._client.get_memory(fact_id)
        except Exception as exc:
            logger.warning("synap memory: could not read back fact %s: %s", fact_id, exc)
            return self._memory_doc(facts)
        stamp = record.get("updated_at") or record.get("created_at") or ""
        facts.insert(
            0,
            {
                "id": fact_id,
                "content": _one_line(str(record.get("content", ""))),
                "category": _CATEGORY_BY_BUCKET.get(str(record.get("memory_type", "")), "context"),
                "confidence": _confidence(record.get("confidence")),
                "createdAt": str(stamp),
                "source": "synap",
            },
        )
        return self._memory_doc(facts)

    def shutdown_flush(self, timeout: float) -> bool:
        """Writes are synchronous per call; nothing is buffered locally."""
        return True

    def close(self) -> None:
        """Release the HTTP client (gateway shutdown hook)."""
        self._client.close()

    # ── async offload (blocking-io gate: never run httpx on the event loop) ──
    async def aadd(
        self,
        thread_id: str,
        messages: list[Any],
        *,
        agent_name: str | None = None,
        user_id: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        await asyncio.to_thread(self.add, thread_id, messages, agent_name=agent_name, user_id=user_id, trace_id=trace_id)

    async def aget_context(
        self,
        user_id: str | None,
        *,
        agent_name: str | None = None,
        thread_id: str | None = None,
        query: str | None = None,
    ) -> str:
        return await asyncio.to_thread(self.get_context, user_id, agent_name=agent_name, thread_id=thread_id, query=query)

    async def asearch(
        self,
        query: str,
        top_k: int = 5,
        *,
        user_id: str | None = None,
        agent_name: str | None = None,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.search, query, top_k, user_id=user_id, agent_name=agent_name, category=category)
