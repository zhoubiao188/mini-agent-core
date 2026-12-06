"""The agent loop: explicit stop conditions instead of "while True"."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .budget import Budget
from .memory import ConversationMemory
from .trace import Tracer
from .types import LLM, LLMResponse, Message, Usage

__all__ = ["Agent", "AgentResult", "DEFAULT_SYSTEM_PROMPT"]

DEFAULT_SYSTEM_PROMPT = """You are a careful tool-using assistant.

Rules:
1. Use a tool only when it is needed to ground the answer. Never invent tool results.
2. Read tool errors and fix the arguments before retrying. Do not repeat the same failing call.
3. When you have enough information, stop calling tools and answer concisely.
4. If a tool is unavailable or fails after retries, say what is missing instead of guessing.
"""


@dataclass
class AgentResult:
    answer: str
    stop_reason: str
    steps: int
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    trace_id: str = ""
    tool_calls: list[str] = field(default_factory=list)
    error: str | None = None
    messages: list[Message] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.stop_reason == "final"

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "stop_reason": self.stop_reason,
            "steps": self.steps,
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
            },
            "cost_usd": round(self.cost_usd, 6),
            "trace_id": self.trace_id,
            "tool_calls": self.tool_calls,
            "error": self.error,
        }


class Agent:
    """A small ReAct-style loop with production guardrails.

    The loop depends on two abstractions only: :class:`~miniagent.types.LLM`
    and :class:`~miniagent.tools.ToolRegistry`.
    """

    def __init__(
        self,
        llm: LLM,
        tools,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        budget: Budget | None = None,
        tracer: Tracer | None = None,
        memory: ConversationMemory | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.budget = budget or Budget()
        self.tracer = tracer or Tracer.null()
        self.memory = memory or ConversationMemory(system_prompt)

    def run(self, task: str) -> AgentResult:
        if not task or not task.strip():
            raise ValueError("task must be a non-empty string")

        tracer = self.tracer
        usage = Usage()
        started = time.monotonic()
        steps = 0
        tool_calls_used: list[str] = []
        tool_call_count = 0
        consecutive_errors = 0
        repeat_counts: dict[str, int] = {}
        stop_reason: str | None = None
        answer = ""
        error: str | None = None

        with tracer.span("agent.run", task=task) as root:
            self.memory.add_user(task)

            for step in range(1, self.budget.max_steps + 1):
                steps = step
                elapsed = time.monotonic() - started
                reason = self.budget.check(usage, tool_call_count, elapsed)
                if reason:
                    stop_reason = reason
                    break

                response = self._call_llm(step)
                if isinstance(response, str):  # error marker
                    stop_reason, error = "llm_error", response
                    break

                usage = usage + response.usage
                self.memory.add_assistant(response.content, response.tool_calls)
                tracer.event(
                    "llm.step",
                    step=step,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    tool_calls=[call.name for call in response.tool_calls],
                )

                if not response.tool_calls:
                    answer = response.content.strip()
                    stop_reason = "final"
                    break

                for call in response.tool_calls:
                    elapsed = time.monotonic() - started
                    reason = self.budget.check(usage, tool_call_count, elapsed)
                    if reason:
                        stop_reason = reason
                        break

                    signature = call.signature()
                    repeat_counts[signature] = repeat_counts.get(signature, 0) + 1
                    if repeat_counts[signature] > self.budget.max_repeated_calls:
                        stop_reason = "repeated_tool_call"
                        tracer.event(
                            "guard.repeated_tool_call",
                            tool=call.name,
                            arguments=call.arguments,
                            occurrences=repeat_counts[signature],
                        )
                        break

                    with tracer.span(f"tool.{call.name}", arguments=call.arguments) as span:
                        outcome = self.tools.execute(call)
                        span.set(
                            ok=outcome.ok,
                            attempts=outcome.attempts,
                            duration_ms=round(outcome.duration_ms, 3),
                            error=outcome.error,
                            output_preview=outcome.content[:500],
                        )

                    tool_call_count += 1
                    tool_calls_used.append(call.name)
                    if outcome.ok:
                        consecutive_errors = 0
                    else:
                        consecutive_errors += 1
                    self.memory.add_tool(
                        outcome.as_tool_message(call.id, call.name)
                    )

                    if consecutive_errors >= self.budget.max_consecutive_tool_errors:
                        stop_reason = "tool_error_budget"
                        tracer.event(
                            "guard.tool_error_budget",
                            consecutive_errors=consecutive_errors,
                            last_error=outcome.error,
                        )
                        break

                if stop_reason:
                    break
            else:
                stop_reason = "max_steps"

            if stop_reason is None:
                stop_reason = "max_steps"
            if not answer:
                answer = self.memory.last_assistant_content()
            if not answer:
                answer = f"[agent stopped before producing an answer: {stop_reason}]"

            cost = self.budget.cost_model.cost(usage)
            root.set(
                stop_reason=stop_reason,
                steps=steps,
                tool_calls=tool_calls_used,
                total_tokens=usage.total_tokens,
                cost_usd=round(cost, 6),
                answer_preview=answer[:500],
                error=error,
            )
            tracer.event(
                "agent.stop",
                reason=stop_reason,
                steps=steps,
                total_tokens=usage.total_tokens,
                cost_usd=round(cost, 6),
            )

        return AgentResult(
            answer=answer,
            stop_reason=stop_reason,
            steps=steps,
            usage=usage,
            cost_usd=cost,
            trace_id=tracer.trace_id,
            tool_calls=tool_calls_used,
            error=error,
            messages=self.memory.messages(),
        )

    def _call_llm(self, step: int) -> LLMResponse | str:
        """Call the model, returning an error string instead of raising."""
        try:
            with self.tracer.span(f"llm.call.{step}") as span:
                response = self.llm.complete(self.memory.messages(), self.tools.specs())
                span.set(
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    tool_calls=[call.name for call in response.tool_calls],
                )
                return response
        except Exception as exc:  # noqa: BLE001 - surfaced in AgentResult
            return f"{type(exc).__name__}: {exc}"
