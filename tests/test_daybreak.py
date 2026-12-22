from __future__ import annotations

import json
from pathlib import Path

import pytest
import respx
from fastapi.testclient import TestClient
from httpx import Response

from codex_openai_ollama_proxy.app import create_app
from codex_openai_ollama_proxy.core.config import Settings
from codex_openai_ollama_proxy.services.model_resolution import resolve_model_alias


def catalog_body(available: bool = True) -> dict:
    return {'models': [
        {'slug': 'gpt-6.1-sol', 'available_access_programs': {
            'cyber': ['standard', 'daybreak_blue'],
            'daybreak_availability': 'available' if available else 'unavailable_for_user',
        }},
        {'slug': 'gpt-6.2-sol', 'available_access_programs': {
            'cyber': ['standard'], 'daybreak_availability': 'unavailable_for_model',
        }},
        {'slug': 'unknown'},
    ]}


def settings_for(tmp_path: Path) -> Settings:
    auth = tmp_path / 'auth.json'
    auth.write_text(json.dumps({'OPENAI_API_KEY': 'test-key'}))
    return Settings(port=8888, auth_path=auth, required_client_api_key=None)


@pytest.mark.parametrize('available', [True, False])
def test_catalog_exposes_only_available_daybreak_aliases(tmp_path, available):
    settings = settings_for(tmp_path)
    with respx.mock as backend:
        backend.get(settings.backend_models_url).mock(return_value=Response(200, json=catalog_body(available)))
        with TestClient(create_app(settings)) as client:
            models = {m['id'] for m in client.get('/v1/models').json()['data']}
            tags = {m['name'] for m in client.get('/api/tags').json()['models']}
    for names in (models, tags):
        assert ('gpt-6.1-sol-daybreak' in names) is available
        assert ('gpt-6.1-sol-high-daybreak' in names) is available
        assert 'gpt-6.2-sol-daybreak' not in names
        assert 'unknown-daybreak' not in names
        assert 'gpt-6.1-sol' in names


@pytest.mark.parametrize('path', ['/v1/chat/completions', '/v1/responses', '/api/chat', '/api/generate'])
@pytest.mark.parametrize('stream', [False, True])
def test_daybreak_alias_reaches_backend_with_base_model_and_access(tmp_path, path, stream):
    settings = settings_for(tmp_path)
    completed = {'type': 'response.completed', 'response': {'status': 'completed'}}
    body = 'data: {"type":"response.output_text.delta","delta":"OK"}\n\n'
    body += 'data: ' + json.dumps(completed) + '\n\ndata: [DONE]\n\n'
    with respx.mock as backend:
        backend.get(settings.backend_models_url).mock(return_value=Response(200, json=catalog_body()))
        route = backend.post(settings.backend_responses_url).mock(return_value=Response(200, text=body, headers={'content-type': 'text/event-stream'}))
        with TestClient(create_app(settings)) as client:
            payload = {'model': 'gpt-6.1-sol-high-daybreak', 'stream': stream}
            if path == '/v1/responses':
                payload.update(input='hello', custom_field={'preserved': True})
            elif path == '/api/generate':
                payload['prompt'] = 'hello'
            else:
                payload['messages'] = [{'role': 'user', 'content': 'hello'}]
            response = client.post(path, json=payload)
    assert response.status_code == 200
    assert 'OK' in response.text
    sent = json.loads(route.calls.last.request.content)
    assert sent['model'] == 'gpt-6.1-sol'
    assert sent['access_programs'] == {'cyber': 'daybreak_blue'}
    assert sent['reasoning']['effort'] == 'high'
    if path == '/v1/responses':
        assert sent['custom_field'] == {'preserved': True}


@pytest.mark.parametrize('path', ['/v1/chat/completions', '/v1/responses'])
def test_unavailable_daybreak_is_rejected_before_generation(tmp_path, path):
    settings = settings_for(tmp_path)
    with respx.mock as backend:
        backend.get(settings.backend_models_url).mock(return_value=Response(200, json=catalog_body(False)))
        with TestClient(create_app(settings)) as client:
            response = client.post(path, json={
                'model': 'gpt-6.1-sol-daybreak', 'input': 'hello',
                'messages': [{'role': 'user', 'content': 'hello'}],
            })
    assert response.status_code == 400
    assert 'Daybreak is not available' in response.text


@pytest.mark.parametrize('model,access,expected', [
    ('gpt-6.1-sol-daybreak', None, {'cyber': 'daybreak_blue'}),
    ('gpt-6.1-sol-daybreak', {'cyber': 'standard', 'future': 'value'}, {'cyber': 'standard', 'future': 'value'}),
    ('gpt-6.1-sol', {'cyber': 'standard'}, {'cyber': 'standard'}),
    ('gpt-6.1-sol', None, None),
])
def test_daybreak_default_respects_explicit_access_and_plain_models(tmp_path, model, access, expected):
    settings = settings_for(tmp_path)
    from codex_openai_ollama_proxy.schemas.openai import ChatCompletionsRequest
    import asyncio
    app = create_app(settings)
    with respx.mock as backend:
        backend.get(settings.backend_models_url).mock(return_value=Response(200, json=catalog_body()))
        request = ChatCompletionsRequest(model=model, access_programs=access, messages=[{'role': 'user', 'content': 'hello'}])
        result = asyncio.run(app.state.proxy_service.convert_chat_to_responses(request))
        assert result.access_programs == expected
        assert result.model == 'gpt-6.1-sol'
    asyncio.run(app.state.backend_client.aclose())
    asyncio.run(app.state.vertex_client.aclose())


def test_daybreak_alias_keeps_longest_model_match():
    assert resolve_model_alias('gpt-6-sol-high-daybreak', ['gpt-6', 'gpt-6-sol']) == ('gpt-6-sol', 'high')
    assert resolve_model_alias('gpt-6-sol-daybreak', ['gpt-6', 'gpt-6-sol']) == ('gpt-6-sol', None)


@pytest.mark.parametrize('refresh_fails', [False, True])
def test_daybreak_catalog_refresh_updates_or_retains_metadata(tmp_path, refresh_fails):
    settings = settings_for(tmp_path)
    app = create_app(settings)
    second = Response(503) if refresh_fails else Response(200, json=catalog_body(False))
    with respx.mock as backend:
        backend.get(settings.backend_models_url).mock(side_effect=[Response(200, json=catalog_body()), second])
        with TestClient(app) as client:
            first = {m['id'] for m in client.get('/v1/models').json()['data']}
            assert 'gpt-6.1-sol-daybreak' in first
            app.state.model_catalog._cache_expires_at = 0
            refreshed = {m['id'] for m in client.get('/v1/models').json()['data']}
    assert ('gpt-6.1-sol-daybreak' in refreshed) is refresh_fails
