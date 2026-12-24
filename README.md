# SmartSearch AI SDK for Python

Version **4.7.1** targets SmartSearch platform **4.7.0**. Python 3.10 or later is required.
This source version does not establish PyPI availability or live deployment qualification.
Maintainers: see [PyPI publishing setup and release steps](docs/PUBLISHING.md).

From a checkout of this version:

```bash
python -m pip install .
```

## Upload documents to one existing Workspace source

Use `WorkspaceUploader` from a trusted backend. Ask your SmartSearch administrator for a Gateway
origin, the Workspace and pushed-document source UUIDs, and a key with the `workspace_upload`
scope restricted to that source. The deployment must support this scope. Save the raw key in
a secret manager and inject it as `SMARTSEARCH_INGESTION_KEY`. Never put it in browser code.

The key permits bulk upserts at
`POST /workspace/v1/workspaces/{workspace_id}/data-sources/{source_id}/documents:bulk`.
It does not grant search, deletion, configuration or agent management. The uploader sends
`Authorization: ApiKey <key>` directly to the Gateway. Use HTTPS. Plain HTTP is accepted
only for local loopback testing.

If an upload returns HTTP 403 with `CRAWLER_MANAGED_SOURCE`, stop sending batches.
Ask the Workspace owner for a separate upload source and key. Update the source ID
and key together. The crawler keeps its original source and permissions.

Prepare `batch.json` with a nonempty `documents` array. See the
[group, role and security key examples](https://github.com/smartsearch-ai/smartsearch-ai-integration-examples/blob/main/docs/WORKPLACE_INGESTION.md)
for a complete sample with linked documents. For the standard
mapping, include these fields in each document.

| Fields | What to supply |
|---|---|
| `document_id`, `source_type` | A stable document ID and the source type configured for the destination |
| `title`, `content`, `source_url`, `updated_at` | The document text, original URL and ISO 8601 modification timestamp |
| `tenant_id` | The destination Workspace's tenant ID |
| `owners`, `groups`, `roles`, `security_keys` | Access lists from the source. Use canonical SmartSearch principal IDs for owners and preserve the intended visibility |

Use your administrator's field mapping when it differs. The uploader passes through custom
fields and optional `source_native_id`, `relationships`, `author`, `published_at`, `snippet`
and `metadata`. The server validates the source contract. The example below wraps the array
in the API's `documents` field for you.

```python
import json
import os
from pathlib import Path

from smartsearch_ai import WorkspaceUploader

documents = json.loads(Path("batch.json").read_text(encoding="utf-8"))["documents"]
with WorkspaceUploader(
    api_url=os.environ["SMARTSEARCH_API_BASE_URL"],
    workspace_id=os.environ["SMARTSEARCH_WORKSPACE_ID"],
    source_id=os.environ["SMARTSEARCH_SOURCE_ID"],
    ingestion_key=os.environ["SMARTSEARCH_INGESTION_KEY"],
) as uploader:
    receipt = uploader.upload_documents(documents)

accepted = receipt.body["accepted_count"]
if accepted != len(documents):
    raise RuntimeError(f"Accepted {accepted} of {len(documents)} documents")
print(f"Accepted {accepted} documents for processing")
```

The SDK sends each batch once and does not follow redirects. A timeout leaves the outcome
uncertain. Check the submission before retrying. Acceptance can precede chunking, embedding
and indexing. Keep the request ID and any returned processing job ID for diagnostics.
Verify retrieval separately with a search credential authorized to read the document.

## Workplace search, answers and chat

The SDK calls the public API through your Gateway `api_url`. Workspace configuration,
membership, document permissions and agentic licensing still apply.

All routes below are `POST /workspace/v1/workspaces/{workspace_id}/...`.

| SDK method | Route | Server behavior |
|---|---|---|
| `workplace().search(...)` | `/search` | Regular retrieval with sources; forces `retrieval_only` |
| `workplace().query(...)` | `/query` | Agentic query; defaults to `retrieval_only`; set `Mode.ANSWER` for an answer |
| `workplace().chat(...)` | `/chat` | Conversational answer; forces `answer`; reuse returned `session_id` |
| `workplace().stream_query(...)` | `/query` | Same query modes, with SSE |
| `workplace().stream_chat(...)` | `/chat` | Conversational answer with SSE |

`query(...)` does **not** select answer mode automatically. The SDK forwards the request's
mode; `/search` and `/chat` enforce their modes on the server. Streaming methods set
`options.stream=true` and `Accept: text/event-stream`; buffered methods request JSON.

```python
import os
from smartsearch_ai import Mode, SmartSearchAi, WorkspaceQueryRequest

with SmartSearchAi(
    api_url=os.environ["SMARTSEARCH_API_BASE_URL"],
    admin_url=os.environ["SMARTSEARCH_ADMIN_URL"],
    auth_url=os.environ["SMARTSEARCH_AUTH_URL"],
    realm=os.environ["SMARTSEARCH_REALM"],
    client_id=os.environ["SMARTSEARCH_CLIENT_ID"],
    client_secret=os.environ["SMARTSEARCH_CLIENT_SECRET"],
    read_timeout=120,
) as client:
    workspace_id = os.environ["SMARTSEARCH_WORKSPACE_ID"]
    workplace = client.workplace()

    retrieved = workplace.search(workspace_id, WorkspaceQueryRequest(query="refund policy"))
    print(retrieved.body)

    answered = workplace.query(
        workspace_id, WorkspaceQueryRequest(query="What is the refund policy?", mode=Mode.ANSWER)
    )
    print(answered.body)

    first = workplace.chat(workspace_id, WorkspaceQueryRequest(query="Explain the refund policy."))
    followup = workplace.chat(workspace_id, WorkspaceQueryRequest(
        query="Does that include subscriptions?", session_id=first.body["session_id"]
    ))
    print(followup.body)

    with workplace.stream_query(workspace_id, WorkspaceQueryRequest(
        query="Summarize the policy.", mode=Mode.ANSWER
    )) as stream:
        for event in stream:
            print(event.event, event.payload)
        print(stream.result.body)  # Authoritative terminal response after run.completed.
```

Use `stream_chat(...)` with `session_id` for streaming conversation turns. Close streams with
`with`; the SDK raises `SmartSearchError` for failed or incomplete streams. Buffered
`WorkspaceResult.body` and streamed result bodies preserve the server's JSON fields.

The equivalent public API answer request uses the same explicit mode:

```bash
curl --fail-with-body "$SMARTSEARCH_API_BASE_URL/workspace/v1/workspaces/$SMARTSEARCH_WORKSPACE_ID/query" \
  -H "Authorization: Bearer $SMARTSEARCH_ACCESS_TOKEN" \
  -H 'Content-Type: application/json' -H 'Accept: application/json' \
  --data '{"query":"What is the refund policy?","mode":"answer"}'
```

## Optional retrieval settings and caller vectors

Version 4.7.0 adds typed `SearchStrategyConfig` and `QueryEmbedding`. Omit the whole strategy
block to use agent/Workspace defaults. A supplied block does not guarantee per-field
inheritance. Existing requests keep their wire format.

```python
from smartsearch_ai import QueryEmbedding, QueryOptions, SearchStrategyConfig, WorkspaceQueryRequest

request = WorkspaceQueryRequest(
    query="refund policy",
    search_strategy_config=SearchStrategyConfig(
        max_variants=3,
        source_type_weights={"pdf": 1.5},
        query_expansion_enabled=True,
        fanout_compiler_version="workspace_typed_fanout_v2",
    ),
)

# Only for a CALLER_VECTORS Workspace configured for this exact model and vector contract.
caller_vector_request = WorkspaceQueryRequest(
    query="refund policy",
    options=QueryOptions(embedding=QueryEmbedding(
        model_id="your-configured-model", model_revision="your-configured-revision",
        shape=[2], values=[0.6, 0.8],  # Replace with the actual model output and dimensions.
    )),
)
```

`SearchStrategyConfig` also supports `enabled`, `freshness_boost_enabled`,
`authority_boost_enabled`, `coverage_selector_enabled` and `max_keyword_expansions`.
Compiler values are `workspace_typed_fanout_v1` or `workspace_typed_fanout_v2`.
Source weights require nonblank keys and finite numbers. Effective strategy limits remain
server-owned.

Embedding values must be a nonempty, finite, rank-one numeric vector within float32 range.
Optional `shape` must equal `[len(values)]`. Model identity, revision (including omission),
dimensions and normalization must match the Workspace's immutable contract; the server
validates that contract. Managed-embedding and lexical-only Workspaces reject caller vectors.
Metric, normalization and target field cannot be overridden. Unknown fields, identity/security
overrides, internal query vectors and server-owned guardrails are not exposed by these models.

These additions cover the public query request fields above, not every platform management API.
Offline wire-contract tests do not establish live authorization, model readiness or deployment
compatibility; qualify those against your configured Gateway and Workspace before release use.

## Registering users

`users().submit_job(...)` registers users through an integration that an administrator set up in SmartSearch
(this SDK cannot create one). Users are created in SmartSearch's sign-in realm either way:

- **Invite** (`KEYCLOAK_INVITE`): each user gets an email to set a SmartSearch password. Send `EnsureItem` without
  `external_identity`.
- **Federated** (`KEYCLOAK_FEDERATED`): each user is linked to their existing account at your identity provider.
  Every `EnsureItem` must carry `external_identity=ExternalIdentity(subject=..., username=...)`.

Named codes (`SmartSearchError.code`, and the code of a failed job item): `INTEGRATION_NOT_FOUND`,
`EXTERNAL_IDENTITY_REQUIRED`, `EXTERNAL_IDENTITY_NOT_SUPPORTED`, importable from `smartsearch_ai`.
