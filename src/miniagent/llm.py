"""LLM adapters.

``OpenAICompatibleLLM`` talks to any ``/chat/completions`` endpoint using only
the standard library, which keeps the demo reproducible without installing an
SDK.  ``FakeLLM`` makes the agent loop and evals deterministic in CI.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

from .types import LLMResponse, Message, ToolCall, ToolSpec, Usage

__all__ = ["FakeLLM", "OpenAICompatibleLLM"]

_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenAICompatibleLLM:
    """Minimal client for OpenAI-compatible chat completions APIs."""

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
        timeout_s: float = 60.0,
        max_retries: int = 2,
        max_tokens: int | None = None,
    ) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_retries = max(0, max_retries)
        self.max_tokens = max_tokens
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required (or pass api_key=...)")

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_message_to_dict(message) for message in messages],
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                    },
                }
                for spec in tools
            ]
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens

        data = self._post("/chat/completions", payload)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected completion payload: {data!r}") from exc

        tool_calls: list[ToolCall] = []
        for index, raw in enumerate(message.get("tool_calls") or []):
            function = raw.get("function") or {}
            raw_arguments = function.get("arguments") or "{}"
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError:
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            tool_calls.append(
                ToolCall(
                    id=raw.get("id") or f"call_{index}",
                    name=function.get("name") or "",
                    arguments=arguments,
                    raw_arguments=raw_arguments,
                )
            )

        raw_usage = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
            completion_tokens=int(raw_usage.get("completion_tokens") or 0),
        )
        return LLMResponse(
            content=message.get("content") or "",
            tool_calls=tool_calls,
            usage=usage,
            raw=data,
        )

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        url = f"{self.base_url}{path}"
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                last_error = RuntimeError(f"HTTP {exc.code} from {url}: {detail}")
                if exc.code not in _RETRYABLE_STATUS or attempt >= self.max_retries:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = RuntimeError(f"request to {url} failed: {exc}")
                if attempt >= self.max_retries:
                    raise last_error from exc
            time.sleep(min(0.5 * (2**attempt), 4.0))
        raise last_error or RuntimeError("request failed")


class FakeLLM:
    """Deterministic LLM used by tests and evals.

    Pass either a sequence of responses (returned in order) or a handler
    ``(messages, tools) -> LLMResponse``.  Every call is recorded in ``calls``
    so tests can assert what the model actually saw.
    """

    def __init__(
        self,
        responses: Iterable[LLMResponse] | None = None,
        handler: Callable[[list[Message], list[ToolSpec]], LLMResponse] | None = None,
    ) -> None:
        self.responses = deque(responses or ())
        self.handler = handler
        self.calls: list[tuple[list[Message], list[ToolSpec]]] = []

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        self.calls.append((list(messages), list(tools)))
        if self.handler is not None:
            return self.handler(messages, tools)
        if not self.responses:
            raise AssertionError("FakeLLM ran out of scripted responses")
        return self.responses.popleft()


def _message_to_dict(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id or "",
            "content": message.content,
        }
    if message.role == "assistant" and message.tool_calls:
        return {
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.raw_arguments
                        or json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in message.tool_calls
            ],
        }
    return {"role": message.role, "content": message.content}
