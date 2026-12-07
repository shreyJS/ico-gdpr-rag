"""Thin wrapper around the Gemini API on Vertex AI.

Authentication uses Application Default Credentials: gcloud login locally, and the Cloud
Run service account in production. There is no API key anywhere.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel


class LLM(Protocol):
    def generate_json(self, system: str, user: str, schema: type[BaseModel]) -> str: ...


class GeminiLLM:
    def __init__(self, *, project: str, location: str, model: str, thinking_level: str = "low"):
        from google import genai

        self._client = genai.Client(vertexai=True, project=project, location=location)
        self._model = model
        self._thinking = thinking_level.upper()

    def generate_json(self, system: str, user: str, schema: type[BaseModel]) -> str:
        from google.genai import types

        kwargs = {}
        if self._thinking:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self._thinking)
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,  # forces well-formed JSON matching our schema
            max_output_tokens=4096,  # thinking tokens count too, so leave headroom
            **kwargs,
        )
        resp = self._client.models.generate_content(model=self._model, contents=user, config=config)
        return resp.text or ""
