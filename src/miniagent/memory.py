"""Conversation memory with a hard character budget.

Naive "keep the last N messages" pruning can split an assistant message that
contains ``tool_calls`` from the corresponding ``tool`` messages, which makes
the next API call invalid.  This implementation prunes whole user rounds, so
tool-call pairs are never separated.
"""

from __future__ import annotations

from collections.abc import Callable

from .types import Message, ToolCall

__all__ = ["ConversationMemory", "default_summarizer"]


def default_summarizer(text: str, max_chars: int = 600) -> str:
    """Cheap deterministic compression that works without an extra LLM call."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    head = text[: int(max_chars * 0.7)]
    tail = text[-int(max_chars * 0.25) :]
    return f"{head} ...[压缩]... {tail}"


class ConversationMemory:
    """Groups messages into user rounds and prunes the oldest whole rounds.

    A round starts at a ``user`` message and contains every assistant/tool
    message that followed it.  Old rounds are replaced by a summary message,
    which keeps the prompt bounded while preserving tool-call structure.
    """

    def __init__(
        self,
        system_prompt: str = "",
        *,
        max_chars: int = 24_000,
        keep_rounds: int = 4,
        summary_max_chars: int = 1_500,
        summarizer: Callable[[str], str] | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.max_chars = max(200, max_chars)
        self.keep_rounds = max(1, keep_rounds)
        self.summary_max_chars = max(200, summary_max_chars)
        self._summarizer = summarizer or default_summarizer
        self._rounds: list[list[Message]] = []
        self._summary = ""

    # ------------------------------------------------------------------ writes
    def add_user(self, content: str) -> None:
        self._rounds.append([Message(role="user", content=content)])
        self._prune()

    def add_assistant(
        self, content: str = "", tool_calls: list[ToolCall] | None = None
    ) -> None:
        if not self._rounds:
            self._rounds.append([])
        self._rounds[-1].append(
            Message(role="assistant", content=content or "", tool_calls=list(tool_calls or []))
        )
        self._prune()

    def add_tool(self, message: Message) -> None:
        if message.role != "tool":
            raise ValueError("add_tool expects a message with role='tool'")
        if not self._rounds:
            self._rounds.append([])
        self._rounds[-1].append(message)
        self._prune()

    # ------------------------------------------------------------------- reads
    def messages(self) -> list[Message]:
        result: list[Message] = []
        if self.system_prompt:
            result.append(Message(role="system", content=self.system_prompt))
        if self._summary:
            result.append(
                Message(role="system", content=f"[更早对话的压缩摘要]\n{self._summary}")
            )
        for round_messages in self._rounds:
            result.extend(round_messages)
        return result

    def last_assistant_content(self) -> str:
        for round_messages in reversed(self._rounds):
            for message in reversed(round_messages):
                if message.role == "assistant" and message.content:
                    return message.content
        return ""

    @property
    def chars(self) -> int:
        return len(self._render(self.messages()))

    @property
    def summary(self) -> str:
        return self._summary

    @property
    def round_count(self) -> int:
        return len(self._rounds)

    # --------------------------------------------------------------- internals
    def _prune(self) -> None:
        while len(self._rounds) > self.keep_rounds and self._over_budget():
            oldest = self._rounds.pop(0)
            rendered = self._render(oldest)
            summary = self._summarizer(rendered)
            merged = f"{self._summary}\n{summary}".strip()
            if len(merged) > self.summary_max_chars:
                merged = merged[-self.summary_max_chars :]
            self._summary = merged

    def _over_budget(self) -> bool:
        return len(self._render(self.messages())) > self.max_chars

    @staticmethod
    def _render(messages: list[Message]) -> str:
        parts: list[str] = []
        for message in messages:
            if message.role == "tool":
                parts.append(f"tool[{message.name or message.tool_call_id}]: {message.content}")
            elif message.tool_calls:
                calls = ", ".join(f"{c.name}({c.arguments})" for c in message.tool_calls)
                parts.append(f"assistant: {message.content} [calls: {calls}]")
            else:
                parts.append(f"{message.role}: {message.content}")
        return "\n".join(parts)
