"""Regression anchors: Synap async methods must not block the loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from deerflow.agents.memory.backends.synap.synap_manager import SynapMemoryManager


class _BlockingFakeClient:
    """Every method does real blocking file IO, which trips Blockbuster if it runs on the loop."""

    def __init__(self, probe_dir: Path):
        self._probe = probe_dir / "probe.txt"
        self.written = False

    def _block(self) -> None:
        self._probe.write_text("blocked io")

    def create_memory(self, document: str, **kwargs: Any) -> dict[str, Any]:
        self._block()
        self.written = True
        return {"ingestion_id": "i"}

    def fetch_user_context(self, **kwargs: Any) -> dict[str, Any]:
        self._block()
        return {"facts": [{"id": "1", "content": "Lives in Pune"}]}

    def close(self) -> None:
        pass


def _manager(tmp_path: Path, **host_hooks: Any) -> SynapMemoryManager:
    mgr = SynapMemoryManager.from_config({"base_url": "http://synap.test"}, **host_hooks)
    mgr._client = _BlockingFakeClient(tmp_path)
    return mgr


@pytest.mark.asyncio
async def test_async_synap_operations_do_not_block_event_loop(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    messages: list[Any] = [HumanMessage("hello", id="h1"), AIMessage("hi", id="a1")]

    await manager.aadd("thread-1", messages, user_id="alice")
    assert manager._client.written
    assert "Lives in Pune" in await manager.aget_context("alice")
    assert [hit["content"] for hit in await manager.asearch("query", user_id="alice")] == ["Lives in Pune"]


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_hidden", [False, True])
async def test_hidden_message_hook_runs_off_the_event_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_hidden: bool) -> None:
    probe = tmp_path / "hidden-filter.txt"
    outgoing: list[str] = []

    def should_keep(metadata: dict[str, Any]) -> bool:
        probe.write_text("called", encoding="utf-8")
        return keep_hidden

    manager = _manager(tmp_path, should_keep_hidden_message=should_keep)

    def create_memory(document: str, **kwargs: Any) -> dict[str, Any]:
        manager._client._block()
        outgoing.append(document)
        return {"ingestion_id": "i"}

    monkeypatch.setattr(manager._client, "create_memory", create_memory)
    hidden = HumanMessage("hidden context", additional_kwargs={"hide_from_ui": True})
    await manager.aadd("thread-1", [hidden, AIMessage("reply")], user_id="alice")

    assert probe.read_text(encoding="utf-8") == "called"
    assert outgoing == (["User: hidden context\nAssistant: reply"] if keep_hidden else ["Assistant: reply"])
