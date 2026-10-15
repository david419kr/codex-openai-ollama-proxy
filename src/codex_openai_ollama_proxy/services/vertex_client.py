from __future__ import annotations

import asyncio
from typing import Any

import google.auth
import httpx
from google.auth.transport.requests import Request as GoogleAuthRequest

from codex_openai_ollama_proxy.core.config import Settings
from codex_openai_ollama_proxy.core.errors import AuthenticationRefreshError
from codex_openai_ollama_proxy.services.vertex_signatures import VertexSignatureCapture, VertexSignatureStore


def is_vertex_model(model: str) -> bool:
    return model.startswith(("gemini-", "google/gemini-", "vertex/"))


class VertexClient:
    """Use Google's Chat Completions API without losing opaque tool metadata."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._credentials = None
        self._auth_lock = asyncio.Lock()
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(300.0))
        self._signatures = VertexSignatureStore(settings.project_root / "logs" / "vertex-signatures.sqlite3")

    @property
    def chat_url(self) -> str:
        location = self._settings.vertex_location
        host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
        return (
            f"https://{host}/v1/projects/{self._settings.vertex_project}"
            f"/locations/{location}/endpoints/openapi/chat/completions"
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _refresh_credentials(self, force: bool) -> str:
        if self._credentials is None:
            self._credentials, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
        if force or not self._credentials.valid:
            self._credentials.refresh(GoogleAuthRequest())
        return self._credentials.token

    async def _access_token(self, force: bool = False) -> str:
        async with self._auth_lock:
            try:
                return await asyncio.to_thread(self._refresh_credentials, force)
            except Exception as exc:
                raise AuthenticationRefreshError(
                    "Vertex AI ADC authentication failed. Configure GOOGLE_APPLICATION_CREDENTIALS "
                    "or run gcloud auth application-default login."
                ) from exc

    def prepare_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self._settings.vertex_enabled:
            raise ValueError("Vertex AI is disabled; set GOOGLE_GENAI_USE_VERTEXAI=true")
        if not self._settings.vertex_project:
            raise ValueError("GOOGLE_CLOUD_PROJECT is required for Vertex AI")
        # Only change routing aliases; retain explicit nulls, extra_content and extra_body.
        result = dict(payload)
        model = result["model"]
        if model.startswith("vertex/"):
            model = model.removeprefix("vertex/")
        if model.startswith("gemini-"):
            model = f"google/{model}"
        result["model"] = model
        effort = result.pop("reasoningEffort", None)
        if effort is not None and "reasoning_effort" not in result:
            result["reasoning_effort"] = effort
        return result

    async def open_chat(self, payload: dict[str, Any]) -> httpx.Response:
        payload = self.prepare_payload(payload)
        payload = await asyncio.to_thread(self._signatures.restore, self._signature_scope(payload["model"]), payload)
        token = await self._access_token()
        response = await self._send(payload, token)
        if response.status_code == 401:
            await response.aclose()
            token = await self._access_token(force=True)
            response = await self._send(payload, token)
        return response

    def _signature_scope(self, model: str) -> str:
        return f"{self._settings.vertex_project}/{self._settings.vertex_location}/{model}"

    def signature_capture(self, model: str) -> VertexSignatureCapture:
        model = self.prepare_payload({"model": model})["model"]
        return VertexSignatureCapture(self._signatures, self._signature_scope(model))

    async def _send(self, payload: dict[str, Any], token: str) -> httpx.Response:
        request = self._client.build_request(
            "POST", self.chat_url, json=payload,
            headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"},
        )
        return await self._client.send(request, stream=True)
