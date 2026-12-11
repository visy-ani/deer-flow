# Synap memory backend

Uses [Synap](https://github.com/maximem-ai/maximem_synap_core) as DeerFlow's memory store: Synap Cloud, or a self-hosted Synap Core server (open source, Apache 2.0). Extraction, deduplication and storage run on the Synap server, so the backend makes no local LLM calls and holds no memory state worth persisting. It is the only remote backend where the Settings page can add, edit and delete facts.

## Configuration

```yaml
memory:
  enabled: true
  injection_enabled: true
  manager_class: synap
  mode: middleware            # or "tool"
  backend_config:
    base_url: http://localhost:8000     # self-hosted Core default, or your Synap Cloud server
    # api_key: $SYNAP_API_KEY           # Cloud, or Core started with SYNAP_API_TOKEN
    # allow_insecure_http: false        # required to send api_key over plain http
    # customer_id: acme                 # only for a B2B Synap instance (see Identity)
    max_injection_chars: 6000
    max_results: 20
    fact_list_limit: 50
    retrieval_mode: fast                # fast | accurate
    create_fact_wait_seconds: 20
    failure_policy:
      read: fail_open                   # fail_open | fail_closed
```

| Key | Default | Description |
|---|---|---|
| `base_url` | `http://localhost:8000` | Synap server. Must be an absolute http(s) URL. |
| `api_key` | none | Bearer token. Synap Cloud needs an API key; Synap Core accepts requests without one unless started with `SYNAP_API_TOKEN`. Plain http plus a key needs `allow_insecure_http: true`. |
| `customer_id` | none | Sent with every call. Required when the Synap instance is B2B (strict isolation); leave it unset on a B2C instance, where a server that enforces the B2C contract rejects it with HTTP 400. |
| `timeout_seconds` / `connect_timeout_seconds` | `10.0` / `3.0` | HTTP timeouts. |
| `message_char_limit` | `8000` | Per-message cap on writes. |
| `max_injection_chars` | `6000` | Cap on the text `get_context` returns (the host applies no budget). |
| `max_results` | `20` | Memories requested per `get_context`. |
| `fact_list_limit` | `50` | Memories requested per Settings-page listing. |
| `listing_query` | a broad "everything about this user" query | Query used when no query hint exists (Settings listing, context without a hint). |
| `retrieval_mode` | `fast` | `fast` or `accurate` (accurate adds server-side LLM work and latency). |
| `ingest_mode` | `long-range` | Synap ingestion mode for conversation writes: `fast` or `long-range`. |
| `fact_document_type` | `ai-chat-conversation` | Synap document type for `create_fact` text. |
| `create_fact_wait_seconds` | `20` | How long `create_fact` waits for extraction to name the new memory. |
| `failure_policy.read` | `fail_open` | Recall failure handling: log and return empty, or `fail_closed` (raise `MemoryReadError`). |

## Run Synap Core locally

Synap Core runs from a Docker Compose file and needs a model for extraction (a provider API key, or a local Ollama). See the [Synap Core quickstart](https://github.com/maximem-ai/maximem_synap_core#quickstart). With no `SYNAP_API_TOKEN` set, Core runs unauthenticated and logs a warning at startup; keep it off public networks, or set the token and the matching `api_key` here.

## Identity and scope

Synap's scope hierarchy is client, customer, user. `conversation_id` is not a tier.

- DeerFlow `user_id` is Synap `user_id`, unchanged. A call without a user id is a no-op or an empty read; there is no shared fallback.
- On a B2C Synap instance (`user_context_isolation: equals_customer`) send the user id only. On a B2B instance set `customer_id`. The server decides; a wrong choice can return HTTP 400, which `failure_policy` handles like any other failed call.
- `thread_id` travels as write metadata (`deerflow_thread_id`) and is not a scope. `agent_name` is stored as metadata on writes but memory is **not** isolated per agent: `supports_agent_scoped_management` is false, so the gateway answers an agent-scoped management call with 501.

## Behavior notes

- **Writes.** `add()` receives the whole thread each turn. The backend remembers which messages it already sent (bounded, in process) and posts only the new ones as one `ai-chat-conversation` document to `POST /api/v1/memories/create`. After a restart the first turn of a thread can resend old messages; Synap returns the earlier result for identical content in the same scope, so an exact resend is not re-extracted.
- **Reads.** `get_context` and `search` call `POST /v1/context/user/fetch`. `get_context` uses the host's `query` hint when given and groups results into Preferences, Facts, Episodes, Events and Emotions. DeerFlow categories map as `preferences` to `preference`, `facts` to `knowledge`, everything else to `context`.
- **Settings listing is a window, not a dump.** Synap's runtime API has no list-all call, so `get_memory` / `export_memory` / `reload_memory` return the top `fact_list_limit` memories for `listing_query`.
- **`create_fact` is extraction, not a raw insert.** Synap reads the text, decides what to store and returns the memory id when ingestion completes. The stored text may be reworded, and `category` / `confidence` are assigned by Synap (the API cannot set them). If extraction stores nothing the call fails with a message saying so; if it is still running after `create_fact_wait_seconds` the call fails and the fact appears later.
- **`update_fact` edits text only.** Synap's PATCH changes content; `category` and `confidence` arguments are not applied and the returned document shows the values Synap holds. A call with no content is rejected.
- **Ownership.** Synap's `GET/PATCH/DELETE /api/v1/memories/{id}` routes are scoped to the API client, not the user. The backend therefore only edits or deletes ids it has served to that same user (after one re-list if needed) and answers 404 otherwise.
- **Not implemented (501).** `clear_memory` and `import_memory`: Synap has no per-user clear or import on the runtime API (delete-by-scope is a Cloud management route with separate credentials).
- **Tool mode** works: `memory_search`, `memory_add`, `memory_update` and `memory_delete` all map to the methods above. `memory_add` blocks for up to `create_fact_wait_seconds`.

## Tests

```bash
cd backend
PYTHONPATH=. uv run pytest tests/test_synap_memory_backend.py tests/blocking_io/test_synap_memory_backend.py
```

Tests use a mocked HTTP transport only; no Synap server is needed.
