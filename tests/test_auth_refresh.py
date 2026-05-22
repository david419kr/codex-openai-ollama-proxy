from __future__ import annotations

import json
from pathlib import Path

import respx
from fastapi.testclient import TestClient
from httpx import Response

from codex_openai_ollama_proxy.app import create_app
from codex_openai_ollama_proxy.core.config import Settings


def write_auth_file(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def build_settings(auth_path: Path) -> Settings:
    return Settings(
        port=8888,
        auth_path=auth_path,
        required_client_api_key=None,
        service_name="codex-openai-ollama-proxy",
        service_version="0.1.0",
    )


def test_refreshes_token_and_retries(tmp_path: Path) -> None:
    auth_path = tmp_path / "auth.json"
    write_auth_file(
        auth_path,
        {
            "tokens": {
                "access_token": "old_access",
                "refresh_token": "refresh_123",
                "account_id": "acct_1",
            }
        },
    )

    settings = build_settings(auth_path)
    app = create_app(settings)
    backend_body = (
        'data: {"type":"response.output_text.delta","delta":"Hello after refresh"}\n\n'
        'data: {"type":"response.completed","response":{"usage":{"input_tokens":4,"output_tokens":3,"total_tokens":7}}}\n\n'
        "data: [DONE]\n\n"
    )

    with respx.mock(assert_all_called=True) as respx_mock:
        backend_route = respx_mock.post(settings.backend_responses_url).mock(
            side_effect=[
                Response(401, text="expired"),
                Response(200, text=backend_body),
            ]
        )
        refresh_route = respx_mock.post(settings.oauth_token_url).mock(
            return_value=Response(
                200,
                json={
                    "access_token": "new_access",
                    "refresh_token": "new_refresh",
                    "account_id": "acct_1",
                },
            )
        )

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-5.4",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["choices"][0]["message"]["content"] == "Hello after refresh"
        assert backend_route.call_count == 2
        assert refresh_route.called

    refreshed = json.loads(auth_path.read_text(encoding="utf-8"))
    assert refreshed["tokens"]["access_token"] == "new_access"
    assert refreshed["tokens"]["refresh_token"] == "new_refresh"
    assert refreshed["last_refresh"]


def test_reloads_auth_file_and_retries_before_refresh(tmp_path: Path) -> None:
    auth_path = tmp_path / "auth.json"
    write_auth_file(
        auth_path,
        {
            "tokens": {
                "access_token": "old_access",
                "refresh_token": "old_refresh",
                "account_id": "acct_1",
            }
        },
    )

    settings = build_settings(auth_path)
    app = create_app(settings)
    backend_body = (
        'data: {"type":"response.output_text.delta","delta":"Hello after reload"}\n\n'
        'data: {"type":"response.completed","response":{"usage":{"input_tokens":4,"output_tokens":3,"total_tokens":7}}}\n\n'
        "data: [DONE]\n\n"
    )
    seen_authorizations: list[str] = []

    def backend_side_effect(request):
        authorization = request.headers.get("authorization", "")
        seen_authorizations.append(authorization)
        if authorization == "Bearer old_access":
            write_auth_file(
                auth_path,
                {
                    "tokens": {
                        "access_token": "external_access",
                        "refresh_token": "external_refresh",
                        "account_id": "acct_1",
                    }
                },
            )
            return Response(401, text="expired")
        return Response(200, text=backend_body)

    with respx.mock(assert_all_called=False) as respx_mock:
        backend_route = respx_mock.post(settings.backend_responses_url).mock(
            side_effect=backend_side_effect
        )
        refresh_route = respx_mock.post(settings.oauth_token_url).mock(
            return_value=Response(
                200,
                json={
                    "access_token": "refresh_access",
                    "refresh_token": "refresh_token",
                    "account_id": "acct_1",
                },
            )
        )

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-5.4",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["choices"][0]["message"]["content"] == "Hello after reload"
        assert backend_route.call_count == 2
        assert seen_authorizations == ["Bearer old_access", "Bearer external_access"]
        assert not refresh_route.called

    current = json.loads(auth_path.read_text(encoding="utf-8"))
    assert current["tokens"]["access_token"] == "external_access"
    assert current["tokens"]["refresh_token"] == "external_refresh"
    assert "last_refresh" not in current
