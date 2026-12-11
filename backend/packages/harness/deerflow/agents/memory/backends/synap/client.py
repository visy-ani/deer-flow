"""Minimal synchronous Synap HTTP client for the memory backend.

Deliberately dependency-light: plain httpx against the Synap REST API that
both Synap Cloud and the self-hosted Synap Core server expose. Authentication
is an optional bearer token: Synap Cloud needs an API key, and Synap Core
accepts requests without one unless the operator set ``SYNAP_API_TOKEN``.
"""

from __future__ import annotations

from typing import Any

import httpx

from .config import SynapConfig


class SynapRequestError(RuntimeError):
    """A Synap API call failed (transport error or non-2xx response)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class SynapClient:
    def __init__(self, config: SynapConfig, *, transport: httpx.BaseTransport | None = None) -> None:
        # `transport` exists so tests can inject httpx.MockTransport (Mem0Client precedent).
        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        self._http = httpx.Client(
            base_url=config.base_url,
            headers=headers,
            timeout=httpx.Timeout(config.timeout_seconds, connect=config.connect_timeout_seconds),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def _request(self, method: str, path: str, *, json: Any = None, params: dict[str, Any] | None = None) -> Any:
        try:
            response = self._http.request(method, path, json=json, params=params)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = ""
            try:
                body = exc.response.json()
                detail = str(body.get("detail", "")) if isinstance(body, dict) else ""
            except ValueError:
                pass
            raise SynapRequestError(
                f"Synap request failed: {method} {path}: HTTP {exc.response.status_code} {detail}".strip(),
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise SynapRequestError(f"Synap request failed: {method} {path}: {exc}") from exc
        if not response.content:
            return None
        try:
            return response.json()
        except ValueError as exc:
            # A proxy or maintenance page answering 200 with HTML must not read as success.
            raise SynapRequestError(f"Synap returned a non-JSON response: {method} {path}: {exc}") from exc

    @staticmethod
    def _identity(user_id: str, customer_id: str | None) -> dict[str, Any]:
        body: dict[str, Any] = {"user_id": user_id}
        if customer_id:
            body["customer_id"] = customer_id
        return body

    def create_memory(
        self,
        document: str,
        *,
        user_id: str,
        customer_id: str | None,
        document_type: str,
        mode: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """POST /api/v1/memories/create. Queues an ingestion; the memory ids exist only after it completes."""
        body = {**self._identity(user_id, customer_id), "document": document, "document_type": document_type, "mode": mode, "metadata": metadata or {}}
        data = self._request("POST", "/api/v1/memories/create", json=body)
        if not isinstance(data, dict) or not data.get("ingestion_id"):
            raise SynapRequestError("Synap create returned no ingestion_id")
        return data

    def ingestion_status(self, ingestion_id: str) -> dict[str, Any]:
        """GET /api/v1/memories/status/{id}."""
        data = self._request("GET", f"/api/v1/memories/status/{ingestion_id}")
        if not isinstance(data, dict):
            raise SynapRequestError("Synap status returned an invalid body")
        return data

    def get_memory(self, memory_id: str) -> dict[str, Any]:
        """GET /api/v1/memories/{id}."""
        data = self._request("GET", f"/api/v1/memories/{memory_id}")
        if not isinstance(data, dict):
            raise SynapRequestError("Synap get returned an invalid body")
        return data

    def update_memory(self, memory_id: str, content: str) -> dict[str, Any]:
        """PATCH /api/v1/memories/{id}. ``replace`` is explicit: the server's default ``smart-merge`` is not built and falls back to replace."""
        data = self._request("PATCH", f"/api/v1/memories/{memory_id}", json={"document": content, "merge_strategy": "replace"})
        if not isinstance(data, dict):
            raise SynapRequestError("Synap update returned an invalid body")
        return data

    def delete_memory(self, memory_id: str, *, user_id: str, customer_id: str | None) -> dict[str, Any]:
        """DELETE /api/v1/memories/{id}."""
        data = self._request("DELETE", f"/api/v1/memories/{memory_id}", params=self._identity(user_id, customer_id))
        return data if isinstance(data, dict) else {}

    def fetch_user_context(
        self,
        *,
        user_id: str,
        customer_id: str | None,
        queries: list[str],
        max_results: int,
        mode: str,
    ) -> dict[str, Any]:
        """POST /v1/context/user/fetch. Returns the raw ``context`` object (by-type lists or a ranked ``items`` list)."""
        body = {
            **self._identity(user_id, customer_id),
            "search_query": queries,
            "max_results": max_results,
            "types": ["all"],
            "mode": mode,
            # No conversation_id is sent and the server must not assemble short-term conversation context here.
            "include_conversation_context": False,
            "include_source_evidence": False,
        }
        data = self._request("POST", "/v1/context/user/fetch", json=body)
        context = data.get("context") if isinstance(data, dict) else None
        if not isinstance(context, dict):
            raise SynapRequestError("Synap fetch returned no context object")
        return context
