"""Public Workplace 4.7 request and HTTP contracts; no live server required."""

import json

import httpx
import pytest
from pydantic import ValidationError

from smartsearch_ai import Mode, QueryEmbedding, QueryOptions, SearchStrategyConfig, Workplace, WorkspaceQueryRequest
from smartsearch_ai._auth import BearerCredential
from smartsearch_ai.workplace import _Transport

WS = "00000000-0000-4000-8000-000000000001"
STRATEGY = {
    "enabled": True,
    "max_variants": 3,
    "freshness_boost_enabled": False,
    "authority_boost_enabled": True,
    "source_type_weights": {"pdf": 1.5},
    "query_expansion_enabled": True,
    "coverage_selector_enabled": False,
    "max_keyword_expansions": 2,
    "fanout_compiler_version": "workspace_typed_fanout_v2",
}
EMBEDDING = {"model_id": "example-model", "model_revision": "r1", "shape": [2], "values": [0.6, 0.8]}


@pytest.mark.parametrize("method,route,streaming", [
    ("search", "search", False), ("query", "query", False), ("chat", "chat", False),
    ("stream_query", "query", True), ("stream_chat", "chat", True),
])
@pytest.mark.parametrize("mode", [None, Mode.RETRIEVAL_ONLY, Mode.ANSWER])
def test_route_mode_and_optional_fields_reach_public_api(method, route, streaming, mode):
    sent = []
    response_body = {"status": "COMPLETED", "answer": "Answer", "sources": [{"title": "Policy"}],
                     "session_id": "session-1", "future_field": {"preserved": True}}

    def respond(request):
        sent.append(request)
        if streaming:
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=(
                "event: run.completed\ndata: " + json.dumps({"payload": response_body}) + "\n\n").encode())
        return httpx.Response(200, json=response_body)

    kwargs = {} if mode is None else {"mode": mode}
    request = WorkspaceQueryRequest(
        query="refund policy", session_id="session-1", **kwargs,
        search_strategy_config=SearchStrategyConfig(**STRATEGY),
        options=QueryOptions(embedding=QueryEmbedding(**EMBEDDING)),
    )
    before = request.to_dict()
    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        workplace = Workplace(_Transport(http, "https://api.example.com", BearerCredential("test-token"), 60))
        result = getattr(workplace, method)(WS, request)
        if streaming:
            with result:
                list(result)
                result = result.result
        assert result.body == response_body
    assert len(sent) == 1
    assert str(sent[0].url) == f"https://api.example.com/workspace/v1/workspaces/{WS}/{route}"
    assert sent[0].method == "POST"
    assert sent[0].headers["Accept"] == ("text/event-stream" if streaming else "application/json")
    body = json.loads(sent[0].content)
    assert body["mode"] == (mode.value if mode else "retrieval_only")
    assert body["search_strategy_config"] == STRATEGY
    assert body["options"]["embedding"] == EMBEDDING
    assert body["session_id"] == "session-1"
    assert body["options"].get("stream", False) is streaming
    assert request.to_dict() == before


def test_optional_fields_preserve_existing_payload_and_minimal_embedding():
    body = WorkspaceQueryRequest(query="q").to_dict()
    assert "search_strategy_config" not in body
    assert "embedding" not in body["options"]
    assert SearchStrategyConfig().to_dict() == {}
    assert QueryEmbedding(values=[1, 0]).to_dict() == {"values": [1.0, 0.0]}


@pytest.mark.parametrize("values", [[], [True], ["1"], [None], [[1]], [float("nan")],
                                    [float("inf")], [3.5e38], [-3.5e38]])
def test_embedding_rejects_non_float32_vectors(values):
    with pytest.raises(ValidationError):
        QueryEmbedding(values=values)


@pytest.mark.parametrize("shape", [[], [1], [1, 2], [True], ["2"], [0], [-2]])
def test_embedding_rejects_wrong_rank_or_shape(shape):
    with pytest.raises(ValidationError):
        QueryEmbedding(values=[0.6, 0.8], shape=shape)


@pytest.mark.parametrize("weights", [{"": 1}, {" ": 1}, {"pdf": True}, {"pdf": "1"},
                                     {"pdf": float("nan")}, {"pdf": float("inf")}])
def test_strategy_rejects_invalid_source_weights(weights):
    with pytest.raises(ValidationError):
        SearchStrategyConfig(source_type_weights=weights)


@pytest.mark.parametrize("field,value", [
    ("fanout_compiler_version", "unknown"), ("max_variants", True), ("max_keyword_expansions", "2"),
    ("enabled", "true"), ("source_ids", []),
])
def test_strategy_rejects_unknown_or_invalid_fields(field, value):
    with pytest.raises(ValidationError):
        SearchStrategyConfig(**{field: value})


@pytest.mark.parametrize("field", ["metric", "normalization", "target_field", "_ss_ml_vector_exact_", "unknown"])
def test_embedding_rejects_server_owned_and_unknown_fields(field):
    with pytest.raises(ValidationError):
        QueryEmbedding(values=[1.0], **{field: "forbidden"})


@pytest.mark.parametrize("field", ["guardrail", "source_context", "user_context", "tenant_id", "unknown"])
def test_request_rejects_server_owned_and_unknown_fields(field):
    with pytest.raises(ValidationError):
        WorkspaceQueryRequest(query="q", **{field: {}})


def test_options_reject_internal_query_embedding():
    with pytest.raises(ValidationError):
        QueryOptions(query_embedding={"values": [1.0]})


def test_strategy_weights_are_immutable_snapshots_after_validation():
    weights = {"pdf": 1.5}
    strategy = SearchStrategyConfig(source_type_weights=weights)
    request = WorkspaceQueryRequest(query="q", search_strategy_config=strategy)
    weights["pdf"] = float("nan")
    assert strategy.source_type_weights == {"pdf": 1.5}
    assert request.to_dict()["search_strategy_config"]["source_type_weights"] == {"pdf": 1.5}
    with pytest.raises(TypeError):
        strategy.source_type_weights["pdf"] = float("nan")
    with pytest.raises(TypeError):
        del strategy.source_type_weights["pdf"]
    exported = request.to_dict()
    exported["search_strategy_config"]["source_type_weights"]["pdf"] = float("nan")
    assert request.to_dict()["search_strategy_config"]["source_type_weights"] == {"pdf": 1.5}
    assert request.model_copy(deep=True).to_dict() == request.to_dict()
    assert WorkspaceQueryRequest.model_validate(request.to_dict()).to_dict() == request.to_dict()


def test_embedding_sequences_are_immutable_snapshots_after_validation():
    values, shape = [0.6, 0.8], [2]
    embedding = QueryEmbedding(values=values, shape=shape)
    values[0], shape[0] = float("nan"), 3
    assert embedding.to_dict() == {"values": [0.6, 0.8], "shape": [2]}
    with pytest.raises(TypeError):
        embedding.values[0] = float("nan")
