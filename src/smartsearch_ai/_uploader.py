"""Bulk document uploads to one existing Workspace source."""

from __future__ import annotations

import json
from typing import Any, final
from urllib.parse import urlsplit

import httpx

from ._util import canonical_uuid, normalize_base_url, safe_request_id, visible_ascii
from ._version import __version__
from .errors import RequestTimeoutError, SmartSearchError, TransportError, error_type
from .workplace import WorkspaceResult


def _gateway_origin(api_url: str) -> str:
    origin = normalize_base_url(api_url, "api_url")
    parts = urlsplit(origin)
    if parts.path or "\\" in origin or not visible_ascii(origin):
        raise ValueError("api_url must be a Gateway origin without a path")
    try:
        port = parts.port
        host = httpx.URL(origin).host
    except (ValueError, httpx.InvalidURL):
        raise ValueError("api_url must be a valid Gateway origin") from None
    if port == 0 or host != parts.hostname:
        raise ValueError("api_url must have an unambiguous host and port")
    if parts.scheme != "https" and host not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("api_url must use HTTPS except on loopback hosts")
    return origin


def _payload(documents: list[dict[str, Any]]) -> bytes:
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents must be a nonempty list")
    if any(not isinstance(document, dict) or not document for document in documents):
        raise ValueError("Each document must be a nonempty object")

    # Preserve each source's field mapping. The server validates the document contract.
    try:
        return json.dumps(
            {"documents": documents},
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Documents must be valid JSON objects") from None


def _crawler_managed(response: httpx.Response) -> bool:
    try:
        body = response.json()
    except (ValueError, RecursionError):
        return False
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return False
    return error.get("code") in ("CRAWLER_MANAGED_SOURCE", "CRAWLER_OUTPUT_OWNED")


def _receipt(response: httpx.Response) -> WorkspaceResult:
    status = response.status_code
    request_id = safe_request_id(response.headers.get("X-Request-Id"))
    # Error responses can echo documents or credentials. Never copy server text into diagnostics.
    if status == 403 and _crawler_managed(response):
        raise error_type(status)(
            "A crawler manages this source. Ask the Workspace owner for a separate upload source and key.",
            status_code=status,
            code="CRAWLER_MANAGED_SOURCE",
            request_id=request_id,
        )
    if status != 200:
        raise error_type(status)(
            "Workspace upload rejected",
            status_code=status,
            request_id=request_id,
        )

    try:
        body = response.json()
    except (ValueError, RecursionError):
        body = None
    count = body.get("accepted_count") if isinstance(body, dict) else None
    if type(count) is not int or count < 0:
        raise SmartSearchError(
            "Invalid Workspace upload receipt",
            status_code=status,
            request_id=request_id,
        )
    return WorkspaceResult(status, body, request_id)


@final
class WorkspaceUploader:
    """Upload documents using one source's workspace_upload key.

    Use as a context manager. Supply the Gateway origin, canonical lowercase Workspace and
    source UUIDs, and the raw key. This client never exchanges or refreshes the key.
    """

    def __init__(
        self,
        *,
        api_url: str,
        workspace_id: str,
        source_id: str,
        ingestion_key: str,
    ) -> None:
        origin = _gateway_origin(api_url)
        workspace = canonical_uuid(workspace_id, "workspace_id")
        source = canonical_uuid(source_id, "source_id")
        if not isinstance(ingestion_key, str) or not visible_ascii(ingestion_key):
            raise ValueError("ingestion_key must be a raw key without whitespace")

        self._url = (
            f"{origin}/workspace/v1/workspaces/{workspace}"
            f"/data-sources/{source}/documents:bulk"
        )
        self._headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"ApiKey {ingestion_key}",
            "User-Agent": f"smartsearch-ai-python/{__version__}",
        }
        self._http = httpx.Client(
            timeout=httpx.Timeout(60.0, connect=5.0), follow_redirects=False
        )

    def __enter__(self) -> WorkspaceUploader:
        if self._http.is_closed:
            raise RuntimeError("WorkspaceUploader is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Release pooled connections."""
        self._http.close()

    def upload_documents(self, documents: list[dict[str, Any]]) -> WorkspaceResult:
        """Submit one batch once. Compare accepted_count with the batch size before indexing checks."""
        if self._http.is_closed:
            raise RuntimeError("WorkspaceUploader is closed")
        request = httpx.Request(
            "POST", self._url, headers=self._headers, content=_payload(documents)
        )
        failure: SmartSearchError
        try:
            response = self._http.send(request)
        except httpx.TimeoutException:
            failure = RequestTimeoutError("Workspace upload timed out")
        except httpx.HTTPError:
            failure = TransportError("Workspace upload failed")
        else:
            return _receipt(response)

        # Raise outside the handler so the HTTP exception cannot carry a request into the SDK error.
        raise failure
