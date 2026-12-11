"""Tests for the Synap memory backend (config + client + manager), all over a mocked HTTP transport."""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from app.gateway.routers.memory import MemoryResponse
from deerflow.agents.memory.backends.synap.client import SynapClient, SynapRequestError
from deerflow.agents.memory.backends.synap.config import SynapConfig
from deerflow.agents.memory.backends.synap.synap_manager import SynapMemoryManager
from deerflow.agents.memory.manager import MemoryManager, MemoryManagerError, MemoryReadError


class FakeSynap:
    """A small stateful stand-in for the Synap REST API (the routes the backend calls).

    Mirrors the verified wire shapes: ``/api/v1/memories/*`` and ``/v1/context/user/fetch``.
    Memory ids are client-scoped on the real server, so GET/PATCH/DELETE here ignore
    the user on purpose; the backend must enforce ownership itself.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.memories: dict[str, dict[str, Any]] = {}
        self.ingestions: dict[str, dict[str, Any]] = {}
        self.create_extracts = 1
        self.status_sequence: list[str] = ["completed"]
        self.fail_with: int | None = None

    def seed(self, user_id: str, content: str, memory_type: str = "facts") -> str:
        memory_id = str(uuid.uuid4())
        self.memories[memory_id] = {"user_id": user_id, "content": content, "memory_type": memory_type, "confidence": 0.9}
        return memory_id

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.method, request.url.path, body if body is not None else dict(request.url.params)))
        if self.fail_with:
            return httpx.Response(self.fail_with, json={"detail": "boom"})
        path, method = request.url.path, request.method
        if (method, path) == ("POST", "/api/v1/memories/create"):
            ingestion_id = str(uuid.uuid4())
            ids = [self.seed(body["user_id"], body["document"]) for _ in range(self.create_extracts)]
            self.ingestions[ingestion_id] = {"memory_ids": ids, "polls": 0}
            return httpx.Response(200, json={"ingestion_id": ingestion_id, "document_id": "d", "status": "queued", "queued_at": "2026-01-01T00:00:00Z"})
        if method == "GET" and path.startswith("/api/v1/memories/status/"):
            job = self.ingestions[path.rsplit("/", 1)[1]]
            state = self.status_sequence[min(job["polls"], len(self.status_sequence) - 1)]
            job["polls"] += 1
            done = state in ("completed", "partial_success")
            return httpx.Response(200, json={"ingestion_id": path.rsplit("/", 1)[1], "status": state, "memory_ids": job["memory_ids"] if done else [], "error_message": "bad input" if state == "failed" else None})
        if method == "POST" and path == "/v1/context/user/fetch":
            by_bucket: dict[str, list[dict[str, Any]]] = {"facts": [], "preferences": [], "episodes": [], "emotions": [], "temporal_events": []}
            for memory_id, row in self.memories.items():
                if row["user_id"] == body["user_id"]:
                    by_bucket[row["memory_type"]].append({"id": memory_id, "content": row["content"], "confidence": row["confidence"], "said_at": "2026-02-03"})
            return httpx.Response(200, json={"context": by_bucket, "ttl_seconds": 300})
        memory_id = path.rsplit("/", 1)[-1]
        if path.startswith("/api/v1/memories/") and memory_id not in self.memories:
            return httpx.Response(404, json={"detail": "Memory not found"})
        if method == "GET":
            row = self.memories[memory_id]
            return httpx.Response(200, json={"memory_id": memory_id, "memory_type": row["memory_type"], "content": row["content"], "confidence": row["confidence"], "created_at": "2026-02-03T00:00:00Z"})
        if method == "PATCH":
            self.memories[memory_id]["content"] = body["document"]
            row = self.memories[memory_id]
            return httpx.Response(200, json={"memory_id": memory_id, "memory_type": row["memory_type"], "content": row["content"], "confidence": row["confidence"], "created_at": "2026-02-03T00:00:00Z"})
        if method == "DELETE":
            del self.memories[memory_id]
            return httpx.Response(200, json={"memory_id": memory_id, "deleted_at": "2026-02-03T00:00:00Z"})
        return httpx.Response(404, json={"detail": "no route"})

    def called(self, method: str, path_prefix: str) -> list[tuple[str, str, Any]]:
        return [c for c in self.calls if c[0] == method and c[1].startswith(path_prefix)]


def _manager(fake: FakeSynap | None = None, **backend_config: Any) -> tuple[SynapMemoryManager, FakeSynap]:
    fake = fake or FakeSynap()
    mgr = SynapMemoryManager.from_config({"base_url": "http://synap.test", **backend_config})
    mgr._client = SynapClient(mgr._config, transport=fake.transport())
    return mgr, fake


def _msgs(*pairs: tuple[str, str]) -> list[Any]:
    return [SimpleNamespace(type=kind, content=text, id=f"m-{i}", additional_kwargs={}) for i, (kind, text) in enumerate(pairs)]


class TestSynapConfig:
    def test_defaults_target_a_local_core_server_without_auth(self):
        cfg = SynapConfig.from_backend_config(None)
        assert cfg.base_url == "http://localhost:8000"
        assert cfg.api_key is None
        assert cfg.customer_id is None
        assert cfg.retrieval_mode == "fast"
        assert cfg.max_injection_chars == 6000
        assert cfg.read_fail_closed is False

    def test_parses_knobs_and_ignores_unknown_keys(self):
        cfg = SynapConfig.from_backend_config({"base_url": "https://synap.example.com/", "api_key": "synap_x", "customer_id": " acme ", "max_results": "7", "failure_policy": {"read": "fail_closed"}, "storage_path": "/tmp/x", "unknown": 1})
        assert cfg.base_url == "https://synap.example.com"
        assert cfg.customer_id == "acme"
        assert cfg.max_results == 7
        assert cfg.read_fail_closed is True
        assert cfg.storage_path == "/tmp/x"

    def test_http_with_api_key_requires_opt_in(self):
        with pytest.raises(ValueError, match="allow_insecure_http"):
            SynapConfig.from_backend_config({"base_url": "http://internal:8000", "api_key": "k"})
        with pytest.raises(ValueError, match="allow_insecure_http"):
            SynapConfig.from_backend_config({"base_url": "HTTP://internal:8000", "api_key": "k", "allow_insecure_http": "false"})
        assert SynapConfig.from_backend_config({"base_url": "http://internal:8000", "api_key": "k", "allow_insecure_http": "yes"}).api_key == "k"

    @pytest.mark.parametrize("url", ["localhost:8000", "http://", "ftp://x", "/relative"])
    def test_bad_base_url_fails_fast(self, url):
        with pytest.raises(ValueError, match="base_url"):
            SynapConfig.from_backend_config({"base_url": url})

    @pytest.mark.parametrize("key", ["message_char_limit", "max_injection_chars", "max_results", "fact_list_limit"])
    @pytest.mark.parametrize("value", [0, -1])
    def test_non_positive_caps_rejected(self, key, value):
        with pytest.raises(ValueError, match=key):
            SynapConfig.from_backend_config({key: value})

    def test_bad_number_and_choice_name_the_key(self):
        with pytest.raises(ValueError, match="timeout_seconds"):
            SynapConfig.from_backend_config({"timeout_seconds": "soon"})
        with pytest.raises(ValueError, match="retrieval_mode"):
            SynapConfig.from_backend_config({"retrieval_mode": "turbo"})
        with pytest.raises(ValueError, match="failure_policy"):
            SynapConfig.from_backend_config({"failure_policy": "fail_closed"})


class TestSynapClient:
    def test_authorization_header_only_when_a_key_is_set(self):
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"context": {}})

        for key in (None, "synap_k"):
            client = SynapClient(SynapConfig.from_backend_config({"api_key": key, "allow_insecure_http": True}), transport=httpx.MockTransport(handler))
            client.fetch_user_context(user_id="u", customer_id=None, queries=["q"], max_results=3, mode="fast")
        assert "authorization" not in seen[0].headers
        assert seen[1].headers["authorization"] == "Bearer synap_k"

    def test_fetch_wire_shape(self):
        mgr, fake = _manager(customer_id="acme", retrieval_mode="accurate")
        mgr._client.fetch_user_context(user_id="alice", customer_id="acme", queries=["q"], max_results=4, mode="accurate")
        method, path, body = fake.calls[-1]
        assert (method, path) == ("POST", "/v1/context/user/fetch")
        assert body == {"user_id": "alice", "customer_id": "acme", "search_query": ["q"], "max_results": 4, "types": ["all"], "mode": "accurate", "include_conversation_context": False, "include_source_evidence": False}

    def test_customer_id_omitted_when_unset(self):
        mgr, fake = _manager()
        mgr._client.fetch_user_context(user_id="alice", customer_id=None, queries=["q"], max_results=4, mode="fast")
        assert "customer_id" not in fake.calls[-1][2]

    def test_http_error_carries_status_and_detail(self):
        mgr, fake = _manager()
        fake.fail_with = 503
        with pytest.raises(SynapRequestError, match="503 boom") as info:
            mgr._client.get_memory("x")
        assert info.value.status_code == 503

    def test_non_json_200_is_an_error_not_success(self):
        client = SynapClient(SynapConfig.from_backend_config(None), transport=httpx.MockTransport(lambda r: httpx.Response(200, text="<html>maintenance</html>")))
        with pytest.raises(SynapRequestError, match="non-JSON"):
            client.get_memory("x")

    def test_transport_error_is_wrapped(self):
        def boom(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        client = SynapClient(SynapConfig.from_backend_config(None), transport=httpx.MockTransport(boom))
        with pytest.raises(SynapRequestError, match="refused"):
            client.get_memory("x")

    def test_create_without_ingestion_id_is_an_error(self):
        client = SynapClient(SynapConfig.from_backend_config(None), transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
        with pytest.raises(SynapRequestError, match="ingestion_id"):
            client.create_memory("x", user_id="u", customer_id=None, document_type="ai-chat-conversation", mode="long-range")

    def test_delete_and_patch_wire_shape(self):
        mgr, fake = _manager()
        memory_id = fake.seed("alice", "old")
        mgr._client.update_memory(memory_id, "new")
        mgr._client.delete_memory(memory_id, user_id="alice", customer_id=None)
        assert fake.calls[0] == ("PATCH", f"/api/v1/memories/{memory_id}", {"document": "new", "merge_strategy": "replace"})
        assert fake.calls[1] == ("DELETE", f"/api/v1/memories/{memory_id}", {"user_id": "alice"})


class TestContract:
    def test_supports_search_matches_the_override(self):
        assert SynapMemoryManager.supports_search is True
        assert SynapMemoryManager.search is not MemoryManager.search
        # The base-class invariant would raise at construction if these drifted.
        mgr, _ = _manager()
        assert mgr.mode == "middleware"

    def test_tool_mode_is_accepted(self):
        assert SynapMemoryManager.from_config({"base_url": "http://synap.test"}, mode="tool").mode == "tool"

    def test_fact_crud_and_reload_are_overridden_and_unsupported_ops_stay_501(self):
        for name in ("create_fact", "update_fact", "delete_fact", "reload_memory", "get_memory", "export_memory"):
            assert getattr(SynapMemoryManager, name) is not getattr(MemoryManager, name), name
        mgr, _ = _manager()
        with pytest.raises(NotImplementedError):
            mgr.clear_memory(user_id="alice")
        with pytest.raises(NotImplementedError):
            mgr.import_memory({"facts": []}, user_id="alice")

    def test_agent_scoped_management_is_not_claimed(self):
        assert SynapMemoryManager.supports_agent_scoped_management is False

    def test_manager_class_resolves_through_the_factory_scan(self):
        from deerflow.agents.memory.backends.synap import MANAGER_CLASS
        from deerflow.agents.memory.manager import _resolve_manager_class

        assert MANAGER_CLASS is SynapMemoryManager
        assert _resolve_manager_class("synap") is SynapMemoryManager

    def test_only_allowed_deerflow_import_in_backend_folder(self):
        from pathlib import Path

        import deerflow.agents.memory.backends.synap as pkg

        found = set()
        for path in Path(pkg.__file__).parent.glob("*.py"):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith(("from deerflow", "import deerflow")):
                    found.add(line.split(" import ")[0] + " import " + line.split(" import ")[1].split(",")[0].strip())
        assert {line.split(" import ")[0] for line in found} == {"from deerflow.agents.memory.manager"}


class TestAdd:
    def test_sends_new_messages_as_one_conversation_document(self):
        mgr, fake = _manager()
        mgr.add("thread-1", _msgs(("human", "I live in Pune"), ("ai", "Noted"), ("tool", "ignored")), user_id="alice", agent_name="researcher")
        (_, path, body) = fake.called("POST", "/api/v1/memories/create")[0]
        assert body["document"] == "User: I live in Pune\nAssistant: Noted"
        assert body["user_id"] == "alice"
        assert body["document_type"] == "ai-chat-conversation"
        assert body["mode"] == "long-range"
        assert body["metadata"] == {"source": "deerflow", "deerflow_thread_id": "thread-1", "deerflow_agent": "researcher"}

    def test_thread_and_agent_are_not_scope_tiers(self):
        mgr, fake = _manager()
        mgr.add("thread-1", _msgs(("human", "hi")), user_id="alice", agent_name="researcher")
        body = fake.calls[0][2]
        assert not ({"conversation_id", "scope", "scope_path", "customer_id"} & set(body))

    def test_customer_id_sent_when_configured(self):
        mgr, fake = _manager(customer_id="acme")
        mgr.add("t", _msgs(("human", "hi")), user_id="alice")
        assert fake.calls[0][2]["customer_id"] == "acme"

    def test_whole_thread_resent_each_turn_only_ships_the_new_messages(self):
        mgr, fake = _manager()
        first = _msgs(("human", "one"), ("ai", "reply one"))
        mgr.add("t", first, user_id="alice")
        mgr.add("t", [*first, SimpleNamespace(type="human", content="two", id="m-9", additional_kwargs={})], user_id="alice")
        mgr.add("t", first, user_id="alice")
        docs = [c[2]["document"] for c in fake.called("POST", "/api/v1/memories/create")]
        assert docs == ["User: one\nAssistant: reply one", "User: two"]

    def test_same_text_in_another_thread_or_user_is_not_deduplicated(self):
        mgr, fake = _manager()
        msgs = _msgs(("human", "hello"))
        mgr.add("t1", msgs, user_id="alice")
        mgr.add("t2", msgs, user_id="alice")
        mgr.add("t1", msgs, user_id="bob")
        assert len(fake.called("POST", "/api/v1/memories/create")) == 3

    def test_missing_user_writes_nothing(self):
        mgr, fake = _manager()
        mgr.add("t", _msgs(("human", "hi")), user_id=None)
        mgr.add("t", _msgs(("human", "hi")), user_id="")
        assert fake.calls == []

    def test_empty_and_non_chat_messages_write_nothing(self):
        mgr, fake = _manager()
        mgr.add("t", _msgs(("human", "   "), ("tool", "x"), ("system", "y")), user_id="alice")
        assert fake.calls == []

    def test_message_char_limit_truncates(self):
        mgr, fake = _manager(message_char_limit=5)
        mgr.add("t", _msgs(("human", "abcdefghij")), user_id="alice")
        assert fake.calls[0][2]["document"] == "User: abcde"

    def test_content_blocks_are_flattened(self):
        mgr, fake = _manager()
        message = SimpleNamespace(type="human", content=[{"type": "text", "text": "block one"}, "two"], id="x", additional_kwargs={})
        mgr.add("t", [message], user_id="alice")
        assert fake.calls[0][2]["document"] == "User: block one\ntwo"

    @pytest.mark.parametrize(("keep", "expected"), [(False, "Assistant: reply"), (True, "User: hidden\nAssistant: reply")])
    def test_hidden_messages_follow_the_host_filter(self, keep, expected):
        mgr = SynapMemoryManager.from_config({"base_url": "http://synap.test"}, should_keep_hidden_message=lambda kwargs: keep)
        fake = FakeSynap()
        mgr._client = SynapClient(mgr._config, transport=fake.transport())
        hidden = SimpleNamespace(type="human", content="hidden", id="h", additional_kwargs={"hide_from_ui": True})
        mgr.add("t", [hidden, *_msgs(("ai", "reply"))], user_id="alice")
        assert fake.calls[0][2]["document"] == expected

    def test_hidden_filter_failure_skips_only_that_message(self):
        def broken(_kwargs):
            raise RuntimeError("nope")

        mgr = SynapMemoryManager.from_config({"base_url": "http://synap.test"}, should_keep_hidden_message=broken)
        fake = FakeSynap()
        mgr._client = SynapClient(mgr._config, transport=fake.transport())
        hidden = SimpleNamespace(type="human", content="hidden", id="h", additional_kwargs={"hide_from_ui": True})
        mgr.add("t", [hidden, *_msgs(("human", "visible"))], user_id="alice")
        assert fake.calls[0][2]["document"] == "User: visible"

    def test_failed_write_is_swallowed_and_retried_next_turn(self):
        mgr, fake = _manager()
        msgs = _msgs(("human", "remember this"))
        fake.fail_with = 500
        mgr.add("t", msgs, user_id="alice")  # must not raise into the agent turn
        fake.fail_with = None
        mgr.add("t", msgs, user_id="alice")
        successes = [c for c in fake.called("POST", "/api/v1/memories/create")]
        assert len(successes) == 2
        mgr.add("t", msgs, user_id="alice")
        assert len(fake.called("POST", "/api/v1/memories/create")) == 2


class TestGetContext:
    def test_formats_buckets_and_sends_the_query_hint(self):
        mgr, fake = _manager()
        fake.seed("alice", "Lives in Pune", "facts")
        fake.seed("alice", "Prefers dark mode", "preferences")
        fake.seed("bob", "Bob secret", "facts")
        text = mgr.get_context("alice", query="where do I live", thread_id="t", agent_name="a")
        assert text == "Preferences:\n- Prefers dark mode\nFacts:\n- Lives in Pune"
        assert "Bob secret" not in text
        body = fake.calls[-1][2]
        assert body["search_query"] == ["where do I live"]
        assert body["user_id"] == "alice"
        assert "conversation_id" not in body

    def test_without_a_query_the_listing_query_is_used(self):
        mgr, fake = _manager(listing_query="what is known")
        mgr.get_context("alice")
        assert fake.calls[-1][2]["search_query"] == ["what is known"]

    def test_output_is_capped_at_line_boundaries(self):
        mgr, fake = _manager(max_injection_chars=60)
        for i in range(10):
            fake.seed("alice", f"fact number {i} with some words")
        text = mgr.get_context("alice")
        assert 0 < len(text) <= 60
        assert all(line.startswith(("-", "Facts")) for line in text.splitlines())

    def test_missing_user_is_empty_with_no_calls(self):
        mgr, fake = _manager()
        assert mgr.get_context(None) == ""
        assert fake.calls == []

    def test_fail_open_by_default(self):
        mgr, fake = _manager()
        fake.fail_with = 500
        assert mgr.get_context("alice") == ""

    def test_fail_closed_raises_the_contract_error(self):
        mgr, fake = _manager(failure_policy={"read": "fail_closed"})
        fake.fail_with = 500
        with pytest.raises(MemoryReadError):
            mgr.get_context("alice")
        assert mgr.read_failures_are_fatal is True

    def test_ranked_shape_response_is_understood(self):
        mgr, _ = _manager()
        mgr._client.fetch_user_context = lambda **kw: {"items": [{"id": "1", "content": "Likes tea", "category": "preferences", "rank": 1}]}
        assert mgr.get_context("alice") == "Preferences:\n- Likes tea"


class TestSearch:
    def test_returns_deerflow_shaped_facts(self):
        mgr, fake = _manager()
        fake.seed("alice", "Prefers dark mode", "preferences")
        (hit,) = mgr.search("theme", 5, user_id="alice")
        assert hit["content"] == "Prefers dark mode"
        assert hit["category"] == "preference"
        assert set(hit) >= {"id", "content", "category", "confidence", "createdAt", "source"}

    def test_category_filters_before_the_top_k_slice(self):
        mgr, fake = _manager()
        for i in range(4):
            fake.seed("alice", f"fact {i}", "facts")
        fake.seed("alice", "likes tea", "preferences")
        hits = mgr.search("q", 1, user_id="alice", category="preference")
        assert [h["content"] for h in hits] == ["likes tea"]
        assert fake.calls[-1][2]["max_results"] >= 20  # wider window so the category is not starved

    def test_top_k_and_isolation(self):
        mgr, fake = _manager()
        for i in range(5):
            fake.seed("alice", f"a{i}")
        fake.seed("bob", "bob only")
        hits = mgr.search("q", 3, user_id="alice")
        assert len(hits) == 3 and all("bob" not in h["content"] for h in hits)

    def test_no_user_or_blank_query_is_empty(self):
        mgr, fake = _manager()
        assert mgr.search("q", user_id=None) == []
        assert mgr.search("  ", user_id="alice") == []
        assert fake.calls == []

    def test_fail_open_and_fail_closed(self):
        mgr, fake = _manager()
        fake.fail_with = 500
        assert mgr.search("q", user_id="alice") == []
        strict, fake2 = _manager(failure_policy={"read": "fail_closed"})
        fake2.fail_with = 500
        with pytest.raises(MemoryReadError):
            strict.search("q", user_id="alice")


class TestGetMemoryShape:
    def test_document_casts_to_the_gateway_memory_response(self):
        mgr, fake = _manager()
        fake.seed("alice", "Lives in Pune")
        doc = mgr.get_memory(user_id="alice")
        parsed = MemoryResponse(**doc)
        assert [f.content for f in parsed.facts] == ["Lives in Pune"]
        assert parsed.facts[0].category == "knowledge"
        assert parsed.lastUpdated != ""
        assert set(doc) >= {"version", "lastUpdated", "user", "history", "facts"}

    @pytest.mark.parametrize("failure", [False, True])
    def test_last_updated_is_never_empty(self, failure):
        mgr, fake = _manager()
        fake.fail_with = 500 if failure else None
        for doc in (mgr.get_memory(user_id="alice"), mgr.get_memory(user_id=None), mgr.export_memory(user_id="alice"), mgr.reload_memory(user_id="alice")):
            assert doc["lastUpdated"]
            MemoryResponse(**doc)

    def test_export_matches_get_memory(self):
        mgr, fake = _manager()
        fake.seed("alice", "x")
        assert mgr.export_memory(user_id="alice")["facts"] == mgr.get_memory(user_id="alice")["facts"]

    def test_listing_is_bounded_by_fact_list_limit(self):
        mgr, fake = _manager(fact_list_limit=2)
        for i in range(5):
            fake.seed("alice", f"f{i}")
        assert len(mgr.get_memory(user_id="alice")["facts"]) == 2
        assert fake.calls[-1][2]["max_results"] == 2


class TestCreateFact:
    def test_waits_for_the_memory_id_and_returns_it(self, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda s: None)
        mgr, fake = _manager()
        fake.status_sequence = ["queued", "processing", "completed"]
        doc, fact_id = mgr.create_fact("User is vegetarian", user_id="alice")
        assert fact_id in fake.memories
        assert fake.ingestions and next(iter(fake.ingestions.values()))["polls"] == 3
        assert [f["id"] for f in doc["facts"]].count(fact_id) == 1
        MemoryResponse(**doc)

    def test_create_body_uses_the_documented_sdk_shape(self):
        mgr, fake = _manager(customer_id="acme", fact_document_type="document")
        mgr.create_fact("User is vegetarian", user_id="alice", agent_name="a")
        body = fake.called("POST", "/api/v1/memories/create")[0][2]
        assert body["document"] == "User is vegetarian" and body["customer_id"] == "acme" and body["document_type"] == "document"
        assert body["metadata"]["deerflow_origin"] == "create_fact"

    def test_created_fact_is_owned_by_the_creator(self):
        mgr, fake = _manager()
        _, fact_id = mgr.create_fact("User likes tea", user_id="alice")
        mgr.delete_fact(fact_id, user_id="alice")
        assert fact_id not in fake.memories

    def test_extraction_that_stores_nothing_is_a_clear_error(self):
        mgr, fake = _manager()
        fake.create_extracts = 0
        with pytest.raises(ValueError, match="stored no memory"):
            mgr.create_fact("ok", user_id="alice")

    def test_failed_ingestion_is_a_clear_error(self):
        mgr, fake = _manager()
        fake.status_sequence = ["failed"]
        with pytest.raises(ValueError, match="bad input"):
            mgr.create_fact("ok", user_id="alice")

    def test_timeout_is_reported_not_swallowed(self, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda s: None)
        mgr, fake = _manager(create_fact_wait_seconds=0)
        fake.status_sequence = ["processing"]
        with pytest.raises(MemoryManagerError, match="still processing"):
            mgr.create_fact("ok", user_id="alice")

    def test_requires_user_and_content(self):
        mgr, fake = _manager()
        with pytest.raises(ValueError):
            mgr.create_fact("ok", user_id=None)
        with pytest.raises(ValueError):
            mgr.create_fact("   ", user_id="alice")
        assert fake.calls == []


class TestUpdateAndDeleteFact:
    def test_update_replaces_content_and_returns_server_values(self):
        mgr, fake = _manager()
        fact_id = fake.seed("alice", "old text")
        mgr.get_memory(user_id="alice")
        doc = mgr.update_fact(fact_id, content="new text", category="goal", confidence=0.1, user_id="alice")
        assert fake.memories[fact_id]["content"] == "new text"
        patch = fake.called("PATCH", "/api/v1/memories/")[0][2]
        assert patch == {"document": "new text", "merge_strategy": "replace"}
        edited = next(f for f in doc["facts"] if f["id"] == fact_id)
        assert edited["content"] == "new text"
        assert edited["confidence"] == 0.9  # category/confidence are not settable; the real value is shown

    def test_update_without_content_is_rejected(self):
        mgr, fake = _manager()
        fact_id = fake.seed("alice", "x")
        with pytest.raises(ValueError, match="content"):
            mgr.update_fact(fact_id, category="goal", user_id="alice")
        assert fake.called("PATCH", "/api/v1/memories/") == []

    def test_delete_removes_and_the_returned_doc_omits_it(self):
        mgr, fake = _manager()
        keep = fake.seed("alice", "keep")
        gone = fake.seed("alice", "gone")
        doc = mgr.delete_fact(gone, user_id="alice")
        assert gone not in fake.memories
        assert [f["id"] for f in doc["facts"]] == [keep]
        assert fake.called("DELETE", "/api/v1/memories/")[0][2] == {"user_id": "alice"}

    def test_one_user_cannot_edit_or_delete_anothers_memory_by_id(self):
        mgr, fake = _manager()
        victim = fake.seed("alice", "alice private")
        with pytest.raises(KeyError):
            mgr.delete_fact(victim, user_id="bob")
        with pytest.raises(KeyError):
            mgr.update_fact(victim, content="pwned", user_id="bob")
        assert fake.memories[victim]["content"] == "alice private"
        assert fake.called("DELETE", "/api/v1/memories/") == [] and fake.called("PATCH", "/api/v1/memories/") == []

    def test_ownership_survives_a_cold_cache_through_one_relist(self):
        mgr, fake = _manager()
        mine = fake.seed("alice", "mine")
        mgr.delete_fact(mine, user_id="alice")  # never listed before: the gate re-lists once
        assert mine not in fake.memories

    def test_server_404_maps_to_key_error(self):
        mgr, fake = _manager()
        fact_id = fake.seed("alice", "x")
        mgr.get_memory(user_id="alice")
        del fake.memories[fact_id]
        with pytest.raises(KeyError):
            mgr.delete_fact(fact_id, user_id="alice")

    def test_reload_drops_the_ownership_cache(self):
        mgr, fake = _manager()
        fact_id = fake.seed("alice", "x")
        mgr.get_memory(user_id="alice")
        assert mgr._owns("alice", fact_id)
        fake.fail_with = 500
        mgr.reload_memory(user_id="alice")
        assert not mgr._owns("alice", fact_id)

    def test_user_is_required(self):
        mgr, _ = _manager()
        with pytest.raises(ValueError):
            mgr.delete_fact("x", user_id=None)
        with pytest.raises(ValueError):
            mgr.update_fact("x", content="y", user_id=None)


class TestAsyncAndLifecycle:
    def test_async_entrypoints_delegate(self):
        mgr, fake = _manager()
        fake.seed("alice", "Lives in Pune")

        async def run():
            await mgr.aadd("t", _msgs(("human", "hi")), user_id="alice")
            ctx = await mgr.aget_context("alice", query="where")
            hits = await mgr.asearch("where", 3, user_id="alice")
            return ctx, hits

        ctx, hits = asyncio.run(run())
        assert "Lives in Pune" in ctx and hits[0]["content"] == "Lives in Pune"
        assert fake.called("POST", "/api/v1/memories/create")

    def test_shutdown_flush_true_and_close_releases_client(self):
        mgr, _ = _manager()
        assert mgr.shutdown_flush(1.0) is True
        mgr.close()
        assert mgr._client._http.is_closed
