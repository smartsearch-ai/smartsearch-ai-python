"""Wire and error boundaries of the one-source uploader."""

import json
import traceback

import httpx
import pytest

from smartsearch_ai import (
    AuthenticationError,
    NotFoundError,
    PermissionDeniedError,
    RequestTimeoutError,
    SmartSearchError,
    TransportError,
    WorkspaceResult,
    WorkspaceUploader,
)

WORKSPACE_ID = "a1111111-0000-4000-8000-111111111111"
SOURCE_ID = "b2222222-0000-4000-8000-222222222222"
REQUEST_ID = "c3333333-0000-4000-8000-333333333333"
KEY = "ss_wk_example-fixture"
DOCUMENT = {"document_id": "policy-1", "content": "Confidential policy résumé"}
SETTINGS = {
    "api_url": "https://gateway.example/",
    "workspace_id": WORKSPACE_ID,
    "source_id": SOURCE_ID,
    "ingestion_key": KEY,
}


@pytest.fixture
def requests(monkeypatch):
    sent = []
    responses = []

    def handle(request):
        sent.append(request)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    original_client = httpx.Client

    def client(**kwargs):
        return original_client(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(httpx, "Client", client)
    return sent, responses


def test_upload_documents_to_bound_destination(requests):
    sent, responses = requests
    receipt = {
        "accepted_count": 2,
        "source_id": SOURCE_ID,
        "processing_job_id": "job-1",
    }
    responses.append(
        httpx.Response(200, headers={"X-Request-Id": REQUEST_ID}, json=receipt)
    )
    linked_policy = {
        "document_id": "policy-2",
        "source_native_id": "policy-002",
        "relationships": [
            {
                "type": "references",
                "target": {"source_id": SOURCE_ID, "native_id": "policy-001"},
            }
        ],
        "metadata": {"department": "sales"},
        "custom_title": "My policy",
    }
    documents = [DOCUMENT, linked_policy]

    with WorkspaceUploader(**SETTINGS) as uploader:
        result = uploader.upload_documents(documents)
        assert KEY not in repr(uploader)

    assert result == WorkspaceResult(200, receipt, REQUEST_ID)
    assert len(sent) == 1
    request = sent[0]
    assert request.method == "POST"
    assert str(request.url) == (
        f"https://gateway.example/workspace/v1/workspaces/{WORKSPACE_ID}"
        f"/data-sources/{SOURCE_ID}/documents:bulk"
    )
    assert request.headers["Authorization"] == "ApiKey " + KEY
    assert request.headers["Content-Type"] == "application/json"
    assert request.headers["Accept"] == "application/json"
    assert json.loads(request.content) == {"documents": documents}

    with pytest.raises(RuntimeError):
        uploader.upload_documents(documents)
    assert len(sent) == 1


@pytest.mark.parametrize(
    "url", ["http://localhost:1234", "http://127.0.0.1:4321", "http://[::1]"]
)
def test_loopback_http_is_accepted_for_local_tests(url, requests):
    sent, responses = requests
    responses.append(httpx.Response(200, json={"accepted_count": 1}))
    with WorkspaceUploader(**{**SETTINGS, "api_url": url}) as uploader:
        uploader.upload_documents([DOCUMENT])
    assert str(sent[0].url).startswith(url + "/workspace/")


@pytest.mark.parametrize(
    "overrides",
    [
        {"workspace_id": WORKSPACE_ID.upper()},
        {"workspace_id": WORKSPACE_ID + "/agents"},
        {"source_id": "../escape"},
        {"source_id": SOURCE_ID + "?other=1"},
        {"source_id": " " + SOURCE_ID},
        {"api_url": "http://gateway.example"},
        {"api_url": "http://localhost.example"},
        {"api_url": "http://localhost:invalid"},
        {"api_url": "http://127.0.0.1:99999"},
        {"api_url": "http://localhost:0"},
        {"api_url": "https://user:password@gateway.example"},
        {"api_url": "https://gateway.example/?source=other"},
        {"api_url": "https://gateway.example/#fragment"},
        {"api_url": "https://gateway.example/redirect"},
        {"ingestion_key": ""},
        {"ingestion_key": KEY + "\r\nOther: header"},
        {"ingestion_key": "Bearer user-token"},
        {"ingestion_key": "ApiKey " + KEY},
    ],
)
def test_reject_invalid_configuration_before_transport(overrides, requests):
    sent, _ = requests
    with pytest.raises(ValueError) as failure:
        WorkspaceUploader(**{**SETTINGS, **overrides})
    assert KEY not in str(failure.value)
    assert not sent


@pytest.mark.parametrize(
    "documents",
    [
        None,
        {"documents": [DOCUMENT]},
        [],
        [{}],
        [DOCUMENT, None],
        ["text"],
        [{"content": float("nan")}],
        [{"content": object()}],
    ],
)
def test_invalid_batch_is_not_sent(documents, requests):
    sent, _ = requests
    with WorkspaceUploader(**SETTINGS) as uploader, pytest.raises(ValueError):
        uploader.upload_documents(documents)
    assert not sent


def test_cannot_change_destination_or_credential_between_calls(requests):
    sent, _ = requests
    with WorkspaceUploader(**SETTINGS) as uploader:
        for field in (
            "api_url",
            "workspace_id",
            "source_id",
            "ingestion_key",
            "context",
        ):
            with pytest.raises(TypeError):
                uploader.upload_documents([DOCUMENT], **{field: "override"})
    assert not sent


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (201, SmartSearchError),
        (202, SmartSearchError),
        (301, SmartSearchError),
        (307, SmartSearchError),
        (308, SmartSearchError),
        (401, AuthenticationError),
        (403, PermissionDeniedError),
        (404, NotFoundError),
        (429, SmartSearchError),
        (503, SmartSearchError),
    ],
)
def test_rejections_do_not_redirect_retry_or_echo_provider_content(
    status, expected, requests
):
    sent, responses = requests
    responses.append(
        httpx.Response(
            status,
            headers={"Location": "https://other.example/", "X-Request-Id": REQUEST_ID},
            json={"message": DOCUMENT["content"], "code": KEY},
        )
    )
    with (
        WorkspaceUploader(**SETTINGS) as uploader,
        pytest.raises(expected) as failure,
    ):
        uploader.upload_documents([DOCUMENT])

    assert len(sent) == 1
    assert failure.value.status_code == status
    assert failure.value.request_id == REQUEST_ID
    assert failure.value.raw_body is None
    assert KEY not in str(vars(failure.value))
    assert DOCUMENT["content"] not in str(vars(failure.value))


@pytest.mark.parametrize("code", ["CRAWLER_MANAGED_SOURCE", "CRAWLER_OUTPUT_OWNED"])
def test_crawler_ownership_returns_only_safe_guidance(code, requests):
    sent, responses = requests
    error = {"code": code, "message": KEY + DOCUMENT["content"]}
    responses.append(httpx.Response(403, json={"error": error}))
    with (
        WorkspaceUploader(**SETTINGS) as uploader,
        pytest.raises(PermissionDeniedError) as failure,
    ):
        uploader.upload_documents([DOCUMENT])

    assert len(sent) == 1
    assert failure.value.status_code == 403
    assert failure.value.code == "CRAWLER_MANAGED_SOURCE"
    assert "separate upload source and key" in str(failure.value)
    assert KEY not in str(vars(failure.value))
    assert DOCUMENT["content"] not in str(vars(failure.value))


@pytest.mark.parametrize("body", ["invalid", "[]", '{"error":{"code":[]}}'])
def test_invalid_error_body_stays_generic(body, requests):
    sent, responses = requests
    responses.append(httpx.Response(403, text=body))
    with (
        WorkspaceUploader(**SETTINGS) as uploader,
        pytest.raises(PermissionDeniedError) as failure,
    ):
        uploader.upload_documents([DOCUMENT])

    assert len(sent) == 1
    assert failure.value.code is None
    assert failure.value.message == "Workspace upload rejected"


@pytest.mark.parametrize(
    ("failure_type", "expected"),
    [(httpx.ReadTimeout, RequestTimeoutError), (httpx.ConnectError, TransportError)],
)
def test_transport_failure_does_not_replay_or_retain_request(
    failure_type, expected, requests
):
    sent, responses = requests
    responses.append(failure_type(KEY + DOCUMENT["content"]))
    with (
        WorkspaceUploader(**SETTINGS) as uploader,
        pytest.raises(expected) as failure,
    ):
        uploader.upload_documents([DOCUMENT])

    assert len(sent) == 1
    assert failure.value.__context__ is None
    trace = "".join(traceback.format_exception(failure.value))
    assert KEY not in trace
    assert DOCUMENT["content"] not in trace


@pytest.mark.parametrize(
    "body", ["invalid", "{}", '{"accepted_count":true}', '{"accepted_count":-1}']
)
def test_invalid_success_receipt_is_not_an_accepted_upload(body, requests):
    sent, responses = requests
    responses.append(httpx.Response(200, text=body))
    with WorkspaceUploader(**SETTINGS) as uploader, pytest.raises(SmartSearchError):
        uploader.upload_documents([DOCUMENT])
    assert len(sent) == 1
