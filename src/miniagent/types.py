"""Core data types shared by the agent runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    """A single tool call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""

    def signature(self) -> str:
        """Stable key used for loop detection.

        JSON object key order is normalised so two semantically identical
        calls that only differ in key order are treated as the same call.
        """
        import json

        return f"{self.name}:{json.dumps(self.arguments, sort_keys=True, ensure_ascii=False)}"


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolOutcome:
    """Result of a tool execution, including enough metadata to debug it."""

    ok: bool
    content: str = ""
    error: str | None = None
    attempts: int = 1
    duration_ms: float = 0.0
    retryable: bool = False

    def as_tool_message(self, tool_call_id: str | None, name: str) -> Message:
        body = self.content if self.ok else f"ERROR: {self.error}"
        return Message(role="tool", content=body, tool_call_id=tool_call_id, name=name)


class LLM(Protocol):
    """Minimal interface the agent loop depends on.

    Implement this protocol to plug in any provider.  ``OpenAICompatibleLLM``
    and ``FakeLLM`` in ``miniagent.llm`` are two reference implementations.
    """

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        ...
