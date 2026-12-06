from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import requests


class Nexus:
    """Client for the NVIDIA NIM Chat Completions API."""

    DEFAULT_MODEL = "nvidia/nemotron-3.5-bolt-e4b"

    def __init__(
        self,
        api_key: str | None = None,
        invoke_url: str | None = None,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        timeout: int = 60,
        enable_thinking: bool = False,
    ) -> None:
        self.api_key = api_key or os.getenv("NVIDIA_API_KEY")
        self.invoke_url = invoke_url or os.getenv("INVOKE_URL")
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.enable_thinking = enable_thinking

    def validate_config(self) -> None:
        if not self.api_key:
            raise ValueError(
                "Missing NVIDIA_API_KEY. Set it in .env, as an environment variable, or pass api_key."
            )
        if not self.invoke_url:
            raise ValueError(
                "Missing INVOKE_URL. Set it in .env, as an environment variable, or pass invoke_url."
            )

    def _build_payload(self, messages: list[dict[str, str]], stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stream": stream,
            "messages": messages,
        }
        if self.enable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        return payload

    def _post(self, messages: list[dict[str, str]], stream: bool) -> requests.Response:
        self.validate_config()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        response = requests.post(
            self.invoke_url,
            headers=headers,
            json=self._build_payload(messages, stream=stream),
            stream=stream,
            timeout=self.timeout,
        )
        if not response.ok:
            raise requests.HTTPError(
                f"API request failed ({response.status_code}): {response.text}",
                response=response,
            )
        return response

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Send messages and return the full assistant response."""
        response = self._post(messages, stream=False)
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        return (choices[0].get("message") or {}).get("content") or ""

    def stream_chat(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Send messages and yield assistant content chunks as they arrive."""
        with self._post(messages, stream=True) as response:
            for raw_line in response.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8")
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                chunk = json.loads(data_str)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    yield content
