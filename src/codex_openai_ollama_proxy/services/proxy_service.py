from __future__ import annotations

import asyncio
import json
import logging
import random
from contextlib import aclosing, suppress
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx

from codex_openai_ollama_proxy.core.config import DEFAULT_SYSTEM_INSTRUCTIONS, Settings
from codex_openai_ollama_proxy.core.debug_trace import log_debug_event
from codex_openai_ollama_proxy.core.errors import (
    BackendHTTPError,
    BackendResponseError,
    EmptyBackendResponseError,
)
from codex_openai_ollama_proxy.schemas.backend import ResponsesApiRequest
from codex_openai_ollama_proxy.schemas.events import (
    TextDeltaEvent,
    TextDoneEvent,
    ToolCallChunkEvent,
    UsageEvent,
)
from codex_openai_ollama_proxy.schemas.ollama import OllamaChatRequest, OllamaGenerateRequest
from codex_openai_ollama_proxy.schemas.openai import (
    ChatCompletionsRequest,
    ChatCompletionsResponse,
    ChatMessage,
    ChatResponseMessage,
    Choice,
)
from codex_openai_ollama_proxy.schemas.usage import Usage
from codex_openai_ollama_proxy.services.backend_client import BackendClient
from codex_openai_ollama_proxy.services.content_conversion import convert_messages_to_input
from codex_openai_ollama_proxy.services.event_parser import (
    parse_backend_sse_text,
    stream_events_from_sse_lines,
)
from codex_openai_ollama_proxy.services.model_catalog import ModelCatalogService
from codex_openai_ollama_proxy.services.model_resolution import (
    normalize_ollama_think,
    resolve_model_and_reasoning,
    resolve_temperature,
)
from codex_openai_ollama_proxy.services.stream_state import StreamState
from codex_openai_ollama_proxy.services.vertex_client import is_vertex_model
from codex_openai_ollama_proxy.services.tool_conversion import (
    convert_chat_tools_to_responses,
    convert_tool_choice,
)

LOGGER = logging.getLogger(__name__)
BACKEND_MAX_ATTEMPTS = 3


class ProxyService:
    def __init__(
        self,
        settings: Settings,
        backend_client: BackendClient,
        model_catalog: ModelCatalogService,
    ) -> None:
        self._settings = settings
        self._backend_client = backend_client
        self._model_catalog = model_catalog

    async def proxy_chat_completions(
        self, chat_req: ChatCompletionsRequest
    ) -> ChatCompletionsResponse:
        requested_model = chat_req.model
        responses_req = await self.convert_chat_to_responses(chat_req)
        if not responses_req.input:
            raise ValueError("No non-system input message found (input is empty)")

        response_content, response_tool_calls, usage = await self._request_backend_with_retry(
            responses_req
        )

        finish_reason = "stop" if not response_tool_calls else "tool_calls"
        return ChatCompletionsResponse(
            id=f"chatcmpl-{uuid4()}",
            object="chat.completion",
            created=int(datetime.now(UTC).timestamp()),
            model=requested_model,
            choices=[
                Choice(
                    index=0,
                    message=ChatResponseMessage(
                        role="assistant",
                        content=response_content,
                        tool_calls=response_tool_calls or None,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            usage=usage or Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        )

    async def stream_chat_completions(
        self,
        chat_req: ChatCompletionsRequest,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[str]:
        from codex_openai_ollama_proxy.services.streaming_formatter import OpenAIStreamFormatter

        requested_model = chat_req.model
        responses_req = await self.convert_chat_to_responses(chat_req)
        if not responses_req.input:
            raise ValueError("No non-system input message found (input is empty)")

        formatter = OpenAIStreamFormatter(requested_model)
        state = StreamState()

        async def iterator() -> AsyncIterator[str]:
            yield formatter.role_chunk()
            async with aclosing(self._stream_backend_with_retry(responses_req, is_disconnected)) as events:
                async for event in events:
                    if event is HEARTBEAT_SENTINEL:
                        yield formatter.heartbeat_chunk()
                        continue
                    emit = state.apply(event)
                    if isinstance(event, (TextDeltaEvent, TextDoneEvent)) and emit:
                        yield formatter.content_chunk(event.text)
                    elif isinstance(event, ToolCallChunkEvent) and emit:
                        yield formatter.tool_call_chunk(event)

            if is_disconnected is not None and await is_disconnected():
                return

            yield formatter.final_chunk(state.finish_reason, state.usage)
            yield formatter.done_chunk()

        return iterator()

    async def _request_backend_with_retry(
        self, responses_req: ResponsesApiRequest
    ) -> tuple[str, list[Any], Usage | None]:
        for attempt in range(1, BACKEND_MAX_ATTEMPTS + 1):
            try:
                response_text = await self._backend_client.send_responses_request(responses_req)
                return parse_backend_sse_text(response_text)
            except Exception as exc:
                if attempt == BACKEND_MAX_ATTEMPTS or not is_retryable_backend_error(exc):
                    raise
                await wait_before_backend_retry(exc, attempt)
        raise AssertionError("Unreachable retry state")

    async def _stream_backend_with_retry(
        self,
        responses_req: ResponsesApiRequest,
        is_disconnected: Callable[[], Awaitable[bool]] | None,
    ) -> AsyncIterator[Any]:
        for attempt in range(1, BACKEND_MAX_ATTEMPTS + 1):
            if is_disconnected is not None and await is_disconnected():
                return
            state = StreamState()
            lines = None
            retry_error: Exception
            try:
                lines = await self._backend_client.stream_responses_request(responses_req)
                async with aclosing(stream_events_with_idle_heartbeat(
                    stream_events_from_sse_lines(lines),
                    self._settings.stream_idle_heartbeat_seconds,
                )) as events:
                    async for event in events:
                        if is_disconnected is not None and await is_disconnected():
                            return
                        if event is HEARTBEAT_SENTINEL:
                            yield event
                            continue
                        state.apply(event)
                        # Failed attempts must not leak usage into a later attempt.
                        if not isinstance(event, UsageEvent):
                            yield event
                if not state.has_any_output:
                    raise EmptyBackendResponseError(
                        "Empty content and no tool calls returned from ChatGPT backend"
                    )
                if state.usage is not None:
                    yield UsageEvent(state.usage)
                return
            except Exception as exc:
                if (
                    state.has_any_output
                    or attempt == BACKEND_MAX_ATTEMPTS
                    or not is_retryable_backend_error(exc)
                ):
                    raise
                retry_error = exc
            finally:
                if lines is not None:
                    await maybe_aclose_async_iterator(lines)
            if is_disconnected is not None and await is_disconnected():
                return
            await wait_before_backend_retry(retry_error, attempt)

    async def convert_chat_to_responses(
        self, chat_req: ChatCompletionsRequest
    ) -> ResponsesApiRequest:
        if is_vertex_model(chat_req.model):
            raise ValueError("Use /v1/chat/completions for Vertex AI models; Ollama routes are Codex-only.")
        base_models = await self._model_catalog.get_base_models_for_request(chat_req.model)
        backend_model, reasoning = resolve_model_and_reasoning(
            chat_req.model,
            chat_req.reasoning,
            chat_req.reasoning_effort,
            base_models,
        )
        temperature = resolve_temperature(
            chat_req.model.removesuffix("-daybreak"),
            backend_model,
            reasoning,
            chat_req.temperature,
        )
        converted_tools = convert_chat_tools_to_responses(chat_req.tools)
        converted_tool_choice = convert_tool_choice(chat_req.tool_choice)
        input_items, instructions = convert_messages_to_input(
            chat_req.messages,
            default_instructions=DEFAULT_SYSTEM_INSTRUCTIONS,
        )

        access_programs = await self._daybreak_access_programs(
            chat_req.model, backend_model, chat_req.access_programs,
        )
        responses_request = ResponsesApiRequest(
            model=backend_model,
            instructions=instructions,
            input=input_items,
            tools=converted_tools,
            tool_choice=converted_tool_choice,
            parallel_tool_calls=False,
            temperature=temperature,
            reasoning=reasoning,
            access_programs=access_programs,
            store=False,
            stream=True,
            include=[],
        )
        log_debug_event("transformed_backend_request", payload=responses_request)
        return responses_request

    async def _daybreak_access_programs(
        self, request_model: str, backend_model: str, access_programs: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if not request_model.endswith("-daybreak"):
            return access_programs
        program = await self._model_catalog.get_daybreak_program(backend_model)
        access = dict(access_programs or {})
        access.setdefault("cyber", program)
        return access

    async def open_responses_passthrough(
        self,
        request_body: bytes,
        incoming_headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        try:
            payload = json.loads(request_body)
        except (ValueError, UnicodeDecodeError):
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("model"), str) and payload["model"].endswith("-daybreak"):
            request_model = payload["model"]
            base_models = await self._model_catalog.get_base_models_for_request(request_model)
            backend_model, reasoning = resolve_model_and_reasoning(
                request_model, payload.get("reasoning"), None, base_models,
            )
            payload["access_programs"] = await self._daybreak_access_programs(
                request_model, backend_model, payload.get("access_programs"),
            )
            payload["model"] = backend_model
            if reasoning is not None:
                payload["reasoning"] = reasoning
            request_body = json.dumps(payload).encode("utf-8")
        request_body = apply_default_reasoning_effort_to_responses_body(
            request_body,
            default_effort="xhigh",
        )
        return await self._backend_client.open_responses_passthrough(
            request_body,
            incoming_headers=incoming_headers,
        )

    async def proxy_ollama_chat(self, request: OllamaChatRequest) -> ChatCompletionsResponse:
        chat_request = self._build_chat_request_from_ollama(
            model=request.model,
            messages=request.messages,
            prompt=request.prompt,
            system=request.system,
            stream=request.stream,
            think=request.think,
            tools=getattr(request, "tools", None),
            tool_choice=getattr(request, "tool_choice", None),
        )
        return await self.proxy_chat_completions(chat_request)

    async def stream_ollama_chat(
        self,
        request: OllamaChatRequest,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[str]:
        return await self._stream_ollama(
            request,
            mode="chat",
            is_disconnected=is_disconnected,
        )

    async def stream_ollama_generate(
        self,
        request: OllamaGenerateRequest,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[str]:
        return await self._stream_ollama(
            request,
            mode="generate",
            is_disconnected=is_disconnected,
        )

    async def _stream_ollama(
        self,
        request: OllamaChatRequest | OllamaGenerateRequest,
        *,
        mode: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[str]:
        from codex_openai_ollama_proxy.services.streaming_formatter import OllamaStreamFormatter

        chat_request = self._build_chat_request_from_ollama(
            model=request.model,
            messages=request.messages,
            prompt=request.prompt,
            system=request.system,
            stream=request.stream,
            think=request.think,
            tools=getattr(request, "tools", None),
            tool_choice=getattr(request, "tool_choice", None),
        )
        requested_model = normalize_ollama_model(request.model)
        responses_req = await self.convert_chat_to_responses(chat_request)
        if not responses_req.input:
            raise ValueError("No non-system input message found (input is empty)")

        formatter = OllamaStreamFormatter(requested_model, mode=mode)
        state = StreamState()

        async def iterator() -> AsyncIterator[str]:
            async with aclosing(self._stream_backend_with_retry(responses_req, is_disconnected)) as events:
                async for event in events:
                    if event is HEARTBEAT_SENTINEL:
                        yield formatter.heartbeat_chunk()
                        continue
                    emit = state.apply(event)
                    if isinstance(event, (TextDeltaEvent, TextDoneEvent)) and emit:
                        yield formatter.content_chunk(event.text)
                    elif isinstance(event, ToolCallChunkEvent) and emit and mode == "chat":
                        yield formatter.tool_call_snapshot_chunk(state.tool_calls)

            if is_disconnected is not None and await is_disconnected():
                return

            if mode == "chat" and state.tool_calls:
                yield formatter.tool_calls_chunk(state.tool_calls)

            yield formatter.final_chunk(state.usage)

        return iterator()

    async def proxy_ollama_generate(
        self, request: OllamaGenerateRequest
    ) -> ChatCompletionsResponse:
        chat_request = self._build_chat_request_from_ollama(
            model=request.model,
            messages=request.messages,
            prompt=request.prompt,
            system=request.system,
            stream=request.stream,
            think=request.think,
            tools=None,
            tool_choice=None,
        )
        return await self.proxy_chat_completions(chat_request)

    def _build_chat_request_from_ollama(
        self,
        *,
        model: str,
        messages: list[ChatMessage] | None,
        prompt: str | None,
        system: str | None,
        stream: bool | None,
        think: bool | str | None,
        tools: list[Any] | None,
        tool_choice: Any | None,
    ) -> ChatCompletionsRequest:
        normalized_model = normalize_ollama_model(model)
        resolved_messages = list(messages or [])

        if system and system.strip():
            resolved_messages.insert(
                0,
                ChatMessage(role="system", content=system),
            )

        if not has_non_system_message(resolved_messages):
            if not prompt or not prompt.strip():
                raise ValueError("missing prompt or messages")
            resolved_messages.append(ChatMessage(role="user", content=prompt))

        return ChatCompletionsRequest(
            model=normalized_model,
            messages=resolved_messages,
            temperature=None,
            stream=stream,
            tools=tools,
            tool_choice=tool_choice,
            reasoning=None,
            reasoning_effort=normalize_ollama_think(think),
        )


def normalize_ollama_model(model: str) -> str:
    return model[:-7] if model.endswith(":latest") else model


def is_retryable_backend_error(exc: Exception) -> bool:
    if isinstance(exc, EmptyBackendResponseError):
        return True
    if isinstance(exc, BackendResponseError):
        return exc.retryable
    if isinstance(exc, BackendHTTPError):
        return exc.status_code in {408, 429, 500, 502, 503, 504}
    return isinstance(exc, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError))


async def wait_before_backend_retry(exc: Exception, attempt: int) -> None:
    delay = 2 ** (attempt - 1) + random.uniform(0, 0.25)
    LOGGER.warning(
        "Retrying ChatGPT backend request (attempt %d/%d in %.2fs): %s",
        attempt + 1, BACKEND_MAX_ATTEMPTS, delay, exc,
    )
    await asyncio.sleep(delay)


def has_non_system_message(messages: list[ChatMessage]) -> bool:
    return any(message.role.lower() != "system" for message in messages)


async def maybe_aclose_async_iterator(iterator: object) -> None:
    aclose = getattr(iterator, "aclose", None)
    if callable(aclose):
        await aclose()


def apply_default_reasoning_effort_to_responses_body(
    request_body: bytes,
    *,
    default_effort: str,
) -> bytes:
    try:
        payload = json.loads(request_body)
    except (TypeError, ValueError):
        return request_body

    if not isinstance(payload, dict):
        return request_body

    updated_payload = with_default_reasoning_effort(payload, default_effort=default_effort)
    if updated_payload is payload:
        return request_body

    return json.dumps(
        updated_payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def with_default_reasoning_effort(
    payload: dict[str, Any],
    *,
    default_effort: str,
) -> dict[str, Any]:
    reasoning = payload.get("reasoning")

    if reasoning is None:
        updated_payload = dict(payload)
        updated_payload["reasoning"] = {"effort": default_effort}
        return updated_payload

    if isinstance(reasoning, str):
        if reasoning.strip():
            return payload
        updated_payload = dict(payload)
        updated_payload["reasoning"] = {"effort": default_effort}
        return updated_payload

    if isinstance(reasoning, dict):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort.strip():
            return payload
        if effort is not None and not isinstance(effort, str):
            return payload

        updated_payload = dict(payload)
        updated_reasoning = dict(reasoning)
        updated_reasoning["effort"] = default_effort
        updated_payload["reasoning"] = updated_reasoning
        return updated_payload

    return payload


HEARTBEAT_SENTINEL = object()


async def stream_events_with_idle_heartbeat(
    events: AsyncIterator[Any],
    interval_seconds: float,
) -> AsyncIterator[Any]:
    if interval_seconds <= 0:
        async with aclosing(events):
            async for event in events:
                yield event
        return

    pending: asyncio.Task[Any] | None = asyncio.create_task(anext(events))
    try:
        while pending is not None:
            done, _ = await asyncio.wait({pending}, timeout=interval_seconds)
            if not done:
                yield HEARTBEAT_SENTINEL
                continue

            try:
                event = pending.result()
            except StopAsyncIteration:
                break

            yield event
            pending = asyncio.create_task(anext(events))
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            with suppress(asyncio.CancelledError):
                await pending
        await maybe_aclose_async_iterator(events)
