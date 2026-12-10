from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import respx
from fastapi.testclient import TestClient
from httpx import Response

from codex_openai_ollama_proxy.app import create_app
from codex_openai_ollama_proxy.core.config import Settings
from codex_openai_ollama_proxy.services.usage_extraction import usage_from_object


def detailed_usage() -> dict:
    return {
        'input_tokens': 10000,
        'input_tokens_details': {
            'cached_tokens': 8000,
            'cache_write_tokens': 500,
            'cache_write_tokens_details': {'ephemeral_5m_input_tokens': 500},
            'audio_tokens': 20,
            'future_detail': {'tokens': 12},
        },
        'output_tokens': 100,
        'output_tokens_details': {
            'reasoning_tokens': 60,
            'audio_tokens': 5,
            'accepted_prediction_tokens': 10,
            'rejected_prediction_tokens': 3,
        },
        'total_tokens': 10100,
        'future_usage': {'nested': [1, 2]},
    }


def expected_usage() -> dict:
    result = detailed_usage()
    result['prompt_tokens'] = result.pop('input_tokens')
    result['completion_tokens'] = result.pop('output_tokens')
    result['prompt_tokens_details'] = result.pop('input_tokens_details')
    result['completion_tokens_details'] = result.pop('output_tokens_details')
    return result


@pytest.mark.parametrize('stream', [False, True])
def test_chat_route_preserves_all_usage_details(tmp_path: Path, stream: bool) -> None:
    auth_path = tmp_path / 'auth.json'
    auth_path.write_text(json.dumps({'OPENAI_API_KEY': 'test-key'}))
    settings = Settings(port=8888, auth_path=auth_path, required_client_api_key=None)
    app = create_app(settings)
    body = ''.join(
        f'data: {json.dumps(event)}\n\n'
        for event in [
            {'type': 'response.output_text.delta', 'delta': 'OK'},
            {'type': 'response.completed', 'response': {
                'status': 'completed', 'usage': detailed_usage(),
            }},
        ]
    ) + 'data: [DONE]\n\n'
    with respx.mock(assert_all_called=True) as backend:
        backend.post(settings.backend_responses_url).mock(return_value=Response(200, text=body))
        with TestClient(app) as client:
            response = client.post('/v1/chat/completions', json={
                'model': 'gpt-5.4', 'stream': stream,
                'stream_options': {'include_usage': True},
                'messages': [{'role': 'user', 'content': 'hello'}],
            })
    assert response.status_code == 200
    if stream:
        chunks = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith('data: ') and line != 'data: [DONE]']
        usages = [chunk['usage'] for chunk in chunks if 'usage' in chunk]
        assert usages == [expected_usage()]
        assert response.text.endswith('data: [DONE]\n\n')
    else:
        assert response.json()['usage'] == expected_usage()


def test_usage_conversion_does_not_mutate_upstream() -> None:
    upstream = detailed_usage()
    original = copy.deepcopy(upstream)
    assert usage_from_object(upstream).model_dump() == expected_usage()
    assert upstream == original


def test_chat_usage_details_and_extensions_round_trip() -> None:
    upstream = expected_usage()
    assert usage_from_object(upstream).model_dump() == upstream


def test_missing_details_are_not_invented() -> None:
    assert usage_from_object({'input_tokens': 10, 'output_tokens': 2}).model_dump() == {
        'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12,
    }


@pytest.mark.parametrize('details', [None, {}, {'cached_tokens': 0}])
def test_explicit_empty_or_zero_details_are_preserved(details) -> None:
    usage = usage_from_object({'input_tokens': 10, 'input_tokens_details': details})
    assert usage.model_dump()['prompt_tokens_details'] == details


def test_detail_aliases_merge_with_chat_values_taking_precedence() -> None:
    usage = usage_from_object({
        'prompt_tokens': 10,
        'input_tokens_details': {'cached_tokens': 5, 'audio_tokens': 2},
        'prompt_tokens_details': {'cached_tokens': 6},
    })
    assert usage.model_dump()['prompt_tokens_details'] == {'cached_tokens': 6, 'audio_tokens': 2}


def test_total_aliases_are_normalized_without_losing_extensions() -> None:
    usage = usage_from_object({
        'prompt_token_count': '10', 'completion_token_count': 2,
        'total_token_count': 12, 'billing': {'unit': 'tokens'},
    })
    assert usage.model_dump() == {
        'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12,
        'billing': {'unit': 'tokens'},
    }
