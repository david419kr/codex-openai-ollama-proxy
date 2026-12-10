from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from httpx import Response

from codex_openai_ollama_proxy.app import create_app
from codex_openai_ollama_proxy.core.config import Settings
from codex_openai_ollama_proxy.core.errors import BackendResponseError
from codex_openai_ollama_proxy.services.event_parser import parse_backend_sse_text


TEXT = {"type": "response.output_text.delta", "delta": "Recovered answer"}
TOOL = {
    "type": "response.output_item.added",
    "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file", "arguments": ""},
}
FAILURE = {
    "type": "response.failed",
    "response": {"status": "failed", "error": {"code": "server_error", "message": "upstream generation failed"}},
}
INCOMPLETE = {
    "type": "response.incomplete",
    "response": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
}
COMPLETED = {"type": "response.completed", "response": {"status": "completed"}}
PATHS = ["/v1/chat/completions", "/api/chat", "/api/generate"]


def body(*events: dict) -> str:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"


def request_payload(path: str, stream: bool) -> dict:
    result = {"model": "gpt-5.4", "stream": stream}
    if path == "/api/generate":
        result["prompt"] = "hello"
    else:
        result["messages"] = [{"role": "user", "content": "hello"}]
    return result


def assert_stream_error(response, path: str, code: str | None = None) -> None:
    assert response.status_code == 200  # Streaming headers have already been sent.
    assert '"finish_reason":"stop"' not in response.text
    assert '"finish_reason":"tool_calls"' not in response.text
    assert '"done":true' not in response.text
    assert "data: [DONE]" not in response.text
    if path == "/v1/chat/completions":
        frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert "error" in frames[-1]
        assert "choices" not in frames[-1]
        if code:
            assert frames[-1]["error"]["code"] == code
        assert not any("Proxy error:" in str(frame.get("choices", [])) for frame in frames)
    else:
        assert "error" in json.loads(response.text.splitlines()[-1])


@pytest.fixture
def proxy(tmp_path: Path, monkeypatch):
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(json.dumps({"OPENAI_API_KEY": "test-backend-key"}))
    settings = Settings(port=8888, auth_path=auth_path, required_client_api_key=None, stream_idle_heartbeat_seconds=0)
    retry_wait = AsyncMock()
    monkeypatch.setattr("codex_openai_ollama_proxy.services.proxy_service.wait_before_backend_retry", retry_wait)
    with respx.mock(assert_all_called=False) as router:
        route = router.post(settings.backend_responses_url)
        with TestClient(create_app(settings)) as client:
            yield client, route, retry_wait


@pytest.mark.parametrize("event,code,retryable", [
    (FAILURE, "server_error", True),
    (INCOMPLETE, "max_output_tokens", False),
    ({"type": "error", "code": "invalid_request_error", "message": "bad request"}, "invalid_request_error", False),
    ({"error": {"code": "server_error", "message": "top level failure"}}, "server_error", True),
    ({"type": "response.completed", "response": {"status": "failed", "error": {"code": "invalid_request_error", "message": "bad"}}}, "invalid_request_error", False),
    ({"type": "response.cancelled", "response": {"status": "cancelled"}}, "cancelled", False),
])
def test_backend_failure_events_preserve_reason(event, code, retryable):
    with pytest.raises(BackendResponseError) as caught:
        parse_backend_sse_text(body(event))
    assert caught.value.code == code
    assert caught.value.retryable is retryable
    assert code in str(caught.value)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("stream", [False, True])
def test_empty_response_recovers_before_output(proxy, path, stream):
    client, route, retry_wait = proxy
    route.mock(side_effect=[Response(200, text=body(COMPLETED)), Response(200, text=body(TEXT, COMPLETED))])
    response = client.post(path, json=request_payload(path, stream))
    assert response.status_code == 200
    assert "Recovered answer" in response.text
    assert "Proxy error:" not in response.text
    assert route.call_count == 2
    assert retry_wait.await_count == 1
    assert route.calls[0].request.content == route.calls[1].request.content


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("stream", [False, True])
def test_empty_response_exhaustion_is_an_error(proxy, path, stream):
    client, route, retry_wait = proxy
    route.mock(return_value=Response(200, text=body(COMPLETED)))
    response = client.post(path, json=request_payload(path, stream))
    assert route.call_count == 3
    assert retry_wait.await_count == 2
    if stream:
        assert_stream_error(response, path, "empty_backend_response")
    else:
        assert response.status_code == 502
        assert "error" in response.json()


@pytest.mark.parametrize("failure", [
    Response(200, text=body(FAILURE)),
    Response(200, text=body()),  # Unexpected end before any output.
    Response(503, text="temporarily unavailable"),
    Response(429, text="rate limited"),
    httpx.ReadTimeout("upstream timed out"),
    httpx.RemoteProtocolError("upstream disconnected"),
])
@pytest.mark.parametrize("stream", [False, True])
def test_transient_failures_recover(proxy, failure, stream):
    client, route, retry_wait = proxy
    route.mock(side_effect=[failure, Response(200, text=body(TEXT, COMPLETED))])
    response = client.post(PATHS[0], json=request_payload(PATHS[0], stream))
    assert response.status_code == 200
    assert "Recovered answer" in response.text
    assert "Proxy error:" not in response.text
    assert route.call_count == 2
    assert retry_wait.await_count == 1


@pytest.mark.parametrize("failure", [Response(400, text="bad request"), Response(401, text="unauthorized"), Response(200, text=body(INCOMPLETE))])
@pytest.mark.parametrize("stream", [False, True])
def test_permanent_failure_is_not_retried(proxy, failure, stream):
    client, route, retry_wait = proxy
    route.mock(return_value=failure)
    response = client.post(PATHS[0], json=request_payload(PATHS[0], stream))
    assert route.call_count == 1
    assert retry_wait.await_count == 0
    if stream:
        assert_stream_error(response, PATHS[0])
    else:
        assert response.is_error


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("terminal", [FAILURE, INCOMPLETE, None])
def test_partial_stream_failure_is_not_retried_or_reported_as_success(proxy, path, terminal):
    client, route, retry_wait = proxy
    events = [TEXT] + ([terminal] if terminal else [])
    route.mock(return_value=Response(200, text=body(*events)))
    response = client.post(path, json=request_payload(path, True))
    assert "Recovered answer" in response.text
    assert route.call_count == 1
    assert retry_wait.await_count == 0
    assert_stream_error(response, path)


@pytest.mark.parametrize("path", PATHS[:2])
def test_tool_call_then_failure_is_not_retried(proxy, path):
    client, route, retry_wait = proxy
    route.mock(return_value=Response(200, text=body(TOOL, FAILURE)))
    response = client.post(path, json=request_payload(path, True))
    assert "read_file" in response.text
    assert route.call_count == 1
    assert retry_wait.await_count == 0
    assert_stream_error(response, path, "server_error")


@pytest.mark.parametrize("path", PATHS)
def test_buffered_response_can_retry_after_partial_upstream_output(proxy, path):
    client, route, retry_wait = proxy
    partial = {"type": "response.output_text.delta", "delta": "Discard this attempt"}
    route.mock(side_effect=[Response(200, text=body(partial, FAILURE)), Response(200, text=body(TEXT, COMPLETED))])
    response = client.post(path, json=request_payload(path, False))
    assert response.status_code == 200
    assert "Recovered answer" in response.text
    assert "Discard this attempt" not in response.text
    assert route.call_count == 2
    assert retry_wait.await_count == 1


def test_failed_attempt_usage_is_not_carried_to_retry(proxy):
    client, route, _ = proxy
    usage = {"type": "response.created", "response": {"usage": {"input_tokens": 99, "output_tokens": 99}}}
    route.mock(side_effect=[Response(200, text=body(usage, FAILURE)), Response(200, text=body(TEXT, COMPLETED))])
    response = client.post(PATHS[0], json=request_payload(PATHS[0], True))
    assert '"usage"' not in response.text
    assert '"finish_reason":"stop"' in response.text
