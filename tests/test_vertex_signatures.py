from __future__ import annotations

import copy
import json
import sqlite3

import pytest

from codex_openai_ollama_proxy.services.vertex_signatures import VertexSignatureCapture, VertexSignatureStore


CALL = {"id": "call-a", "function": {"name": "skill", "arguments": '{"name":"apk-reverse"}'}, "extra_content": {"google": {"thought_signature": "original-google-signature"}}}


def payload(*calls):
    return {"messages": [{"role": "assistant", "tool_calls": list(calls)}]}


def stripped():
    call = copy.deepcopy(CALL)
    del call["extra_content"]
    return call


def test_persistent_restore_preserves_explicit_fields_and_parallel_calls(tmp_path):
    path = tmp_path / "signatures.sqlite3"
    store = VertexSignatureStore(path)
    store.remember("model-a", [CALL])
    parallel = {**stripped(), "id": "call-b"}
    request = payload(stripped(), parallel)
    request["messages"][0]["tool_calls"][0]["extra_content"] = {"other": 123}
    restored = VertexSignatureStore(path).restore("model-a", request)
    assert restored["messages"][0]["tool_calls"][0]["extra_content"] == {**CALL["extra_content"], "other": 123}
    assert "extra_content" not in restored["messages"][0]["tool_calls"][1]
    assert "google" not in request["messages"][0]["tool_calls"][0]["extra_content"]
    explicit = copy.deepcopy(CALL)
    explicit["extra_content"]["google"]["thought_signature"] = "client-provided"
    assert store.restore("model-a", payload(explicit)) == payload(explicit)


def test_no_restore_for_changed_model_id_function_or_arguments(tmp_path):
    store = VertexSignatureStore(tmp_path / "signatures.sqlite3")
    store.remember("model-a", [CALL])
    request = payload(stripped())
    assert store.restore("model-b", request) == request
    for field in ("id", "name", "arguments"):
        call = stripped()
        if field == "id":
            call[field] = "different"
        else:
            call["function"][field] = "different"
        assert store.restore("model-a", payload(call)) == payload(call)


def test_cache_eviction_and_expiry(tmp_path, monkeypatch):
    store = VertexSignatureStore(tmp_path / "signatures.sqlite3")
    store.max_entries = 1
    monkeypatch.setattr("codex_openai_ollama_proxy.services.vertex_signatures.time.time", lambda: 100)
    store.remember("model-a", [CALL])
    monkeypatch.setattr("codex_openai_ollama_proxy.services.vertex_signatures.time.time", lambda: 101)
    other = {**CALL, "id": "call-b"}
    store.remember("model-a", [other])
    assert store.restore("model-a", payload(stripped())) == payload(stripped())
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM signatures").fetchone()[0] == 1
    monkeypatch.setattr("codex_openai_ollama_proxy.services.vertex_signatures.time.time", lambda: 101 + store.ttl_seconds + 1)
    unsigned = {**stripped(), "id": "call-b"}
    assert store.restore("model-a", payload(unsigned)) == payload(unsigned)


@pytest.mark.asyncio
async def test_sse_fragments_late_signatures_parallel_calls_and_usage(tmp_path):
    store = VertexSignatureStore(tmp_path / "signatures.sqlite3")
    capture = VertexSignatureCapture(store, "model-a")
    events = [
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": CALL["id"], "function": {"name": "skill", "arguments": '{"name":'}}]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"apk-reverse"}'}}, {"index": 1, "id": "call-b", "function": {"name": "skill", "arguments": '{}'}}]}, "finish_reason": "tool_calls"}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "extra_content": CALL["extra_content"]}]}}]},
        {"choices": [], "usage": {"total_tokens": 5}},
    ]
    raw = ''.join('data: ' + json.dumps(e) + '\r\n\r\n' for e in events) + 'data: [DONE]\r\n\r\n'
    for start in range(0, len(raw), 7):
        await capture.feed(raw[start:start + 7].encode())
    restored = store.restore("model-a", payload(stripped()))
    assert restored["messages"][0]["tool_calls"][0]["extra_content"] == CALL["extra_content"]


@pytest.mark.asyncio
async def test_incomplete_stream_is_not_cached(tmp_path):
    store = VertexSignatureStore(tmp_path / "signatures.sqlite3")
    capture = VertexSignatureCapture(store, "model-a")
    partial = copy.deepcopy(CALL)
    partial["function"]["arguments"] = '{"name":'
    await capture.feed(('data: ' + json.dumps({"choices": [{"delta": {"tool_calls": [partial]}}]}) + '\n\n').encode())
    assert not store.path.exists()


@pytest.mark.asyncio
async def test_complete_call_saved_before_finish_or_done_and_only_once(tmp_path):
    store = VertexSignatureStore(tmp_path / "signatures.sqlite3")
    capture = VertexSignatureCapture(store, "model-a")
    event = ('data: ' + json.dumps({"choices": [{"delta": {"tool_calls": [CALL]}}]}) + '\n\n').encode()
    await capture.feed(event)
    restored = VertexSignatureStore(store.path).restore("model-a", payload(stripped()))
    assert restored["messages"][0]["tool_calls"][0]["extra_content"] == CALL["extra_content"]
    with sqlite3.connect(store.path) as conn:
        saved_at = conn.execute("SELECT saved FROM signatures").fetchone()[0]
    await capture.feed(b'data: {"choices":[],"usage":{"total_tokens":5}}\n\ndata: [DONE]\n\n')
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT saved FROM signatures").fetchone()[0] == saved_at
