"""A small Groq client (OpenAI-compatible API) with retries.

Only Python's standard library is used, so there is nothing extra to install.

Safety: the API key is read from the GROQ_API_KEY environment variable and is only
put in the HTTP header. It is never stored in a field that gets printed, never logged,
and removed from any error message, just in case.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "qwen/qwen3.8-27b"

# transport(url, headers, body) -> (status, response_headers, response_text)
Transport = Callable[[str, dict[str, str], bytes], tuple[int, dict[str, str], str]]


class LLMError(Exception):
    """The LLM call failed in a way we cannot fix by retrying."""


class RateLimitError(LLMError):
    """Groq was still busy (HTTP 429 / 5xx) after all retries."""


class InvalidOutputError(LLMError):
    """The model produced something the API rejected (e.g. not valid JSON).

    This is not a bug in our code: it is a real model mistake, so we keep the raw text."""

    def __init__(self, message: str, raw_output: str):
        super().__init__(message)
        self.raw_output = raw_output


def urllib_transport(url: str, headers: dict[str, str], body: bytes) -> tuple[int, dict[str, str], str]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, dict(r.headers.items()), r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers.items()), e.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError) as e:
        return 599, {}, json.dumps({"error": {"message": f"network error: {e}"}})


class GroqClient:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.7,
        max_retries: int = 5,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
    ):
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise LLMError("GROQ_API_KEY is not set. See the README to add your Groq key.")
        self.__key = key  # double underscore: harder to reach by accident, never in repr
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self._transport = transport
        self._sleep = sleep
        self.calls = 0  # number of successful calls (useful for cost/limit stats)

    def __repr__(self) -> str:
        return f"GroqClient(model={self.model!r}, temperature={self.temperature})"

    def _clean(self, text: str) -> str:
        return text.replace(self.__key, "***")

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Send messages, return the model's text. Retries on rate limits and server errors."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self.__key}",
            "Content-Type": "application/json",
            "User-Agent": "agentautopsy",
        }
        data = json.dumps(body).encode("utf-8")

        for attempt in range(self.max_retries + 1):
            status, resp_headers, text = self._transport(GROQ_URL, headers, data)
            if status == 200:
                self.calls += 1
                return json.loads(text)["choices"][0]["message"].get("content") or ""

            error = _error_body(text)
            if status == 400 and error.get("code") in ("json_validate_failed", "tool_use_failed"):
                raise InvalidOutputError(self._clean(f"model output rejected: {error.get('code')}"),
                                         raw_output=self._clean(error.get("failed_generation", "")))

            if status == 429 or status >= 500:  # "come back later": wait, then retry
                if attempt == self.max_retries:
                    raise RateLimitError(f"Groq still busy after {self.max_retries} retries (HTTP {status}).")
                self._sleep(_wait_seconds(resp_headers, attempt))
                continue

            raise LLMError(self._clean(f"Groq error HTTP {status}: {error.get('message', text[:200])}"))
        raise AssertionError("unreachable")


def _error_body(text: str) -> dict[str, Any]:
    try:
        return json.loads(text).get("error", {}) or {}
    except (json.JSONDecodeError, AttributeError):
        return {}


def _wait_seconds(headers: dict[str, str], attempt: int) -> float:
    """Use Groq's own 'retry-after' if given, else exponential backoff: 1, 2, 4, 8... (max 30s)."""
    for k, v in headers.items():
        if k.lower() == "retry-after":
            try:
                return min(float(v), 60.0)
            except ValueError:
                pass
    return float(min(2**attempt, 30))
