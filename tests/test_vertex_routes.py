from __future__ import annotations

import gzip
import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from codex_openai_ollama_proxy.app import create_app
from codex_openai_ollama_proxy.core.config import Settings
from codex_openai_ollama_proxy.services.vertex_client import VertexClient


def settings(tmp_path: Path, **kwargs) -> Settings:
    return Settings(
        port=8888, auth_path=tmp_path / "missing-codex-auth.json",
        required_client_api_key="local-key", vertex_enabled=True,
        vertex_project="test-project", project_root=tmp_path, **kwargs,
    )


@pytest.fixture
def app(tmp_path):
    app = create_app(settings(tmp_path))
    app.state.vertex_client._access_token = AsyncMock(return_value="google-token")
    return app


AUTH = {"Authorization": "Bearer local-key"}
TOOL = {
    "id": "call-1", "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
    "extra_content": {"google": {"thought_signature": "opaque-signature"}},
}
MESSAGES = [
    {"role": "user", "content": "Weather?"},
    {"role": "assistant", "content": None, "tool_calls": [TOOL]},
    {"role": "tool", "tool_call_id": "call-1", "content": "Sunny"},
]


@pytest.mark.parametrize("model", ["gemini-3.8-flash", "google/gemini-3.8-flash", "vertex/gemini-3.8-flash"])
def test_vertex_preserves_tool_roundtrip_and_extensions(app, model):
    payload = {
        "model": model, "messages": MESSAGES, "reasoning_effort": "low",
        "tools": [{"type": "function", "function": {
            "name": "get_weather", "parameters": {"type": "object"},
        }}],
        "tool_choice": "auto", "parallel_tool_calls": True,
        "response_format": {"type": "json_object"},
        "extra_body": {"google": {"safety_settings": []}},
    }
    reply = {"choices": [{"message": {"content": None, "tool_calls": [TOOL]}}]}
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(app.state.vertex_client.chat_url).respond(json=reply)
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json=payload, headers=AUTH)
    assert response.status_code == 200
    assert response.json() == reply
    sent = json.loads(route.calls.last.request.content)
    assert sent == {**payload, "model": "google/gemini-3.8-flash"}
    assert route.calls.last.request.headers["authorization"] == "Bearer google-token"


def test_vertex_stream_preserves_metadata_and_usage(app):
    chunks = (
        'data: ' + json.dumps({"choices": [{"delta": {"tool_calls": [TOOL]}}]})
        + '\n\ndata: {"choices":[],"usage":{"total_tokens":9}}\n\ndata: [DONE]\n\n'
    )
    with respx.mock as mock:
        mock.post(app.state.vertex_client.chat_url).respond(
            content=gzip.compress(chunks.encode()),
            headers={"Content-Type": "text/event-stream", "Content-Encoding": "gzip"},
        )
        with TestClient(app) as client:
            response = client.post("/chat/completions", json={
                "model": "gemini-3.8-flash", "messages": MESSAGES, "stream": True,
                "stream_options": {"include_usage": True},
            }, headers=AUTH)
    assert response.status_code == 200
    assert response.text == chunks
    assert "content-encoding" not in response.headers


@pytest.mark.parametrize("status", [400, 403, 429, 503])
def test_vertex_errors_keep_http_status_even_for_stream(app, status):
    with respx.mock as mock:
        mock.post(app.state.vertex_client.chat_url).respond(
            status, json={"error": {"message": "upstream error"}},
        )
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json={
                "model": "gemini-3.8-flash", "messages": [], "stream": True,
            }, headers=AUTH)
    assert response.status_code == status
    assert response.json()["error"]["message"] == "upstream error"


def test_vertex_401_refreshes_once(app):
    app.state.vertex_client._access_token = AsyncMock(side_effect=["old", "new"])
    with respx.mock as mock:
        route = mock.post(app.state.vertex_client.chat_url).mock(side_effect=[
            httpx.Response(401, json={"error": "expired"}),
            httpx.Response(200, json={"choices": []}),
        ])
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json={
                "model": "gemini-3.8-flash", "messages": [],
            }, headers=AUTH)
    assert response.status_code == 200
    assert route.calls[1].request.headers["authorization"] == "Bearer new"
    app.state.vertex_client._access_token.assert_any_await(force=True)


def test_vertex_adc_credentials_are_cached_and_refreshed(tmp_path):
    vertex = VertexClient(settings(tmp_path))
    credentials = Mock(valid=False, token="token")
    with patch("google.auth.default", return_value=(credentials, "adc-project")) as default:
        assert vertex._refresh_credentials(False) == "token"
        credentials.refresh.assert_called_once()
        credentials.valid = True
        vertex._refresh_credentials(False)
        credentials.refresh.assert_called_once()
        vertex._refresh_credentials(True)
        assert credentials.refresh.call_count == 2
        default.assert_called_once()


def test_vertex_configuration_and_regional_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "configured-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    monkeypatch.setenv("VERTEX_MODELS", "gemini-3.8-flash, gemini-2.5-flash")
    config = Settings.from_sources([], cwd=tmp_path)
    vertex = VertexClient(config)
    assert vertex.chat_url == (
        "https://us-central1-aiplatform.googleapis.com/v1/projects/configured-project"
        "/locations/us-central1/endpoints/openapi/chat/completions"
    )
    assert config.vertex_models == ("gemini-3.8-flash", "gemini-2.5-flash")


def test_vertex_models_list_and_responses_guard(app):
    app.state.model_catalog.get_exposed_models = AsyncMock(return_value=["gpt-test"])
    with TestClient(app) as client:
        models = client.get("/v1/models", headers=AUTH).json()["data"]
        assert any(model["id"] == "gemini-3.8-flash" and model["owned_by"] == "google" for model in models)
        response = client.post("/v1/responses", json={
            "model": "gemini-3.8-flash", "input": "Hello",
        }, headers=AUTH)
        assert response.status_code == 400
        assert "/v1/chat/completions" in response.json()["error"]["message"]
        assert client.post("/v1/chat/completions", json={
            "model": "gemini-3.8-flash", "messages": [],
        }).status_code == 401
        assert client.post("/api/chat", headers=AUTH, json={
            "model": "gemini-3.8-flash", "messages": MESSAGES, "stream": False,
        }).status_code == 400
    app.state.vertex_client._access_token.assert_not_awaited()


@pytest.mark.parametrize("enabled,project", [(False, "test-project"), (True, None)])
def test_vertex_bad_configuration_never_routes_to_codex(tmp_path, enabled, project):
    config = settings(tmp_path)
    config.vertex_enabled = enabled
    config.vertex_project = project
    with TestClient(create_app(config)) as client:
        response = client.post("/v1/chat/completions", headers=AUTH, json={
            "model": "gemini-3.8-flash", "messages": [],
        })
    assert response.status_code == 400


@pytest.mark.parametrize("stream", [False, True])
def test_vertex_restores_signatures_dropped_by_client(app, stream):
    reply = {"choices": [{"message": {"content": None, "tool_calls": [TOOL]}}]}
    chunks = 'data: ' + json.dumps({"choices": [{"delta": {"tool_calls": [TOOL]}, "finish_reason": "tool_calls"}]}) + '\n\ndata: [DONE]\n\n'
    upstream = httpx.Response(200, text=chunks, headers={"Content-Type": "text/event-stream"}) if stream else httpx.Response(200, json=reply)
    stripped = copy.deepcopy(MESSAGES)
    stripped[1]["tool_calls"][0].pop("extra_content")
    stripped[1]["tool_calls"][0]["function"]["arguments"] = '{ "city" : "Tokyo" }'
    with respx.mock as mock:
        route = mock.post(app.state.vertex_client.chat_url).mock(side_effect=[upstream, httpx.Response(200, json={"choices": []})])
        with TestClient(app) as client:
            first = client.post("/v1/chat/completions", headers=AUTH, json={
                "model": "gemini-3.8-flash", "messages": MESSAGES[:1], "stream": stream,
            })
            assert first.status_code == 200
            assert (first.text == chunks) if stream else (first.json() == reply)
            second = client.post("/v1/chat/completions", headers=AUTH, json={
                "model": "google/gemini-3.8-flash", "messages": stripped,
            })
            assert second.status_code == 200
    sent = json.loads(route.calls.last.request.content)
    assert sent["messages"][1]["tool_calls"][0]["extra_content"] == TOOL["extra_content"]
    assert "extra_content" not in stripped[1]["tool_calls"][0]


def test_vertex_read_timeout_keeps_delivered_tool_signature(app):
    class InterruptedStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield ('data: ' + json.dumps({"choices": [{"delta": {"tool_calls": [TOOL]}}]}) + '\n\n').encode()
            raise httpx.ReadTimeout("upstream stalled after a signed tool call")

        async def aclose(self):
            self.closed = True

    stream = InterruptedStream()
    unsigned = copy.deepcopy(MESSAGES)
    unsigned[1]["tool_calls"][0].pop("extra_content")
    with respx.mock as mock:
        route = mock.post(app.state.vertex_client.chat_url).mock(side_effect=[
            httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=stream),
            httpx.Response(200, json={"choices": []}),
        ])
        with TestClient(app) as client:
            first = client.post("/v1/chat/completions", headers=AUTH, json={
                "model": "gemini-3.8-flash", "messages": MESSAGES[:1], "stream": True,
            })
            assert "opaque-signature" in first.text
            assert '"code": "upstream_read_timeout"' in first.text
            assert stream.closed
            second = client.post("/v1/chat/completions", headers=AUTH, json={
                "model": "gemini-3.8-flash", "messages": unsigned,
            })
            assert second.status_code == 200
    sent = json.loads(route.calls.last.request.content)
    assert sent["messages"][1]["tool_calls"][0]["extra_content"] == TOOL["extra_content"]
