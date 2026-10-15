from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any


class VertexSignatureStore:
    """Retain real Google tool signatures for clients that discard extra_content."""

    max_entries = 4096
    ttl_seconds = 7 * 24 * 60 * 60

    def __init__(self, path: Path) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS signatures "
            "(key TEXT PRIMARY KEY, signature TEXT NOT NULL, saved REAL NOT NULL)"
        )
        return connection

    @staticmethod
    def _key(scope: str, call: dict[str, Any]) -> str | None:
        function = call.get("function", {})
        if not call.get("id") or not function.get("name"):
            return None
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                pass
        identity = [scope, call["id"], function["name"], arguments]
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def remember(self, scope: str, calls: list[dict[str, Any]]) -> None:
        rows = []
        now = time.time()
        for call in calls:
            key = self._key(scope, call)
            signature = (call.get("extra_content") or {}).get("google", {}).get("thought_signature")
            if key and isinstance(signature, str) and signature:
                rows.append((key, signature, now))
        if not rows:
            return
        with closing(self._connect()) as connection, connection:
            connection.executemany("INSERT OR REPLACE INTO signatures VALUES (?, ?, ?)", rows)
            connection.execute("DELETE FROM signatures WHERE saved < ?", (now - self.ttl_seconds,))
            connection.execute(
                "DELETE FROM signatures WHERE key IN "
                "(SELECT key FROM signatures ORDER BY saved DESC LIMIT -1 OFFSET ?)",
                (self.max_entries,),
            )

    def restore(self, scope: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.path.exists():
            return payload
        result = copy.deepcopy(payload)
        with closing(self._connect()) as connection, connection:
            for message in result.get("messages", []):
                if message.get("role") != "assistant":
                    continue
                for call in message.get("tool_calls", []) or []:
                    key = self._key(scope, call)
                    google = (call.get("extra_content") or {}).get("google", {})
                    if not key or google.get("thought_signature"):
                        continue
                    row = connection.execute(
                        "SELECT signature FROM signatures WHERE key = ? AND saved >= ?",
                        (key, time.time() - self.ttl_seconds),
                    ).fetchone()
                    if row:
                        if call.get("extra_content") is None:
                            call["extra_content"] = {}
                        call["extra_content"].setdefault("google", {})["thought_signature"] = row[0]
        return result


class VertexSignatureCapture:
    def __init__(self, store: VertexSignatureStore, scope: str) -> None:
        self.store = store
        self.scope = scope
        self._buffer = b""
        self._data: list[bytes] = []
        self._calls: dict[tuple[int, int], dict[str, Any]] = {}
        self._saved: dict[str, str] = {}

    async def capture_json(self, body: bytes) -> None:
        try:
            payload = json.loads(body)
        except ValueError:
            return
        calls = [
            call for choice in payload.get("choices", [])
            for call in choice.get("message", {}).get("tool_calls", []) or []
        ]
        await asyncio.to_thread(self.store.remember, self.scope, calls)

    async def feed(self, chunk: bytes) -> None:
        self._buffer += chunk
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if line.startswith(b"data:"):
                self._data.append(line[5:].lstrip(b" "))
            elif not line and self._data:
                data = b"\n".join(self._data)
                self._data.clear()
                if data == b"[DONE]":
                    await self._save()
                    self._calls.clear()
                    continue
                try:
                    payload = json.loads(data)
                except ValueError:
                    continue
                for choice_position, choice in enumerate(payload.get("choices", [])):
                    for position, delta in enumerate(choice.get("delta", {}).get("tool_calls", []) or []):
                        key = (choice.get("index", choice_position), delta.get("index", position))
                        call = self._calls.setdefault(key, {"function": {"arguments": ""}})
                        if delta.get("id"):
                            call["id"] = delta["id"]
                        function = delta.get("function", {})
                        if function.get("name"):
                            call["function"]["name"] = function["name"]
                        if function.get("arguments"):
                            call["function"]["arguments"] += function["arguments"]
                        if delta.get("extra_content"):
                            call["extra_content"] = delta["extra_content"]
                # A client can execute a complete call before Vertex finishes the stream.
                await self._save()

    async def _save(self) -> None:
        pending = []
        saved = {}
        for call in self._calls.values():
            arguments = call["function"].get("arguments", "")
            try:
                json.loads(arguments)
            except ValueError:
                continue
            key = self.store._key(self.scope, call)
            signature = (call.get("extra_content") or {}).get("google", {}).get("thought_signature")
            if key and isinstance(signature, str) and signature and self._saved.get(key) != signature:
                pending.append(call)
                saved[key] = signature
        if pending:
            await asyncio.to_thread(self.store.remember, self.scope, pending)
            self._saved.update(saved)
