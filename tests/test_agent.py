from __future__ import annotations

import json

from miniagent import (
    Agent,
    Budget,
    FakeLLM,
    LLMResponse,
    ToolCall,
    ToolRegistry,
    Tracer,
    Usage,
    tool,
)


@tool("Echo the input text.")
def echo(text: str) -> str:
    return text


@tool("Always fails.")
def boom() -> str:
    raise RuntimeError("boom")


def _registry() -> ToolRegistry:
    return ToolRegistry([echo, boom])


def _call(name: str, arguments: dict | None = None, call_id: str = "1") -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments or {})])


def test_happy_path_executes_tool_then_answers() -> None:
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="1", name="echo", arguments={"text": "hi"})],
                usage=Usage(prompt_tokens=10, completion_tokens=4),
            ),
            LLMResponse(content="done", usage=Usage(prompt_tokens=20, completion_tokens=2)),
        ]
    )
    result = Agent(llm, _registry(), budget=Budget(max_steps=4)).run("say hi")

    assert result.ok
    assert result.answer == "done"
    assert result.steps == 2
    assert result.tool_calls == ["echo"]
    assert result.usage.total_tokens == 36
    assert result.messages[-1].role == "assistant"
    tool_messages = [m for m in result.messages if m.role == "tool"]
    assert tool_messages[0].content == "hi"
    assert tool_messages[0].tool_call_id == "1"
    # The second model call must see the tool result.
    assert any(m.role == "tool" for m in llm.calls[1][0])
    # Tool schemas must be passed to the model.
    assert [spec.name for spec in llm.calls[0][1]] == ["echo", "boom"]


def test_max_steps_is_a_stop_reason() -> None:
    llm = FakeLLM(
        handler=lambda messages, tools: _call("echo", {"text": "x"}),
    )
    result = Agent(
        llm,
        _registry(),
        budget=Budget(max_steps=2, max_repeated_calls=5),
    ).run("loop")

    assert result.stop_reason == "max_steps"
    assert result.steps == 2
    assert len(result.tool_calls) == 2
    assert "max_steps" in result.answer


def test_repeated_identical_call_trips_the_guard() -> None:
    llm = FakeLLM(handler=lambda messages, tools: _call("echo", {"text": "same"}))
    result = Agent(
        llm,
        _registry(),
        budget=Budget(max_steps=6, max_repeated_calls=2),
    ).run("repeat")

    assert result.stop_reason == "repeated_tool_call"
    assert result.steps == 3
    assert len(result.tool_calls) == 2


def test_consecutive_tool_errors_trip_the_guard() -> None:
    llm = FakeLLM(handler=lambda messages, tools: _call("boom"))
    result = Agent(
        llm,
        _registry(),
        budget=Budget(
            max_steps=6,
            max_repeated_calls=10,
            max_consecutive_tool_errors=2,
        ),
    ).run("fail")

    assert result.stop_reason == "tool_error_budget"
    assert result.tool_calls == ["boom", "boom"]


def test_unknown_tool_error_is_fed_back_and_recovered() -> None:
    llm = FakeLLM(
        [
            _call("missing", {"x": 1}),
            LLMResponse(content="recovered"),
        ]
    )
    result = Agent(llm, _registry(), budget=Budget(max_steps=3)).run("try")

    assert result.ok
    assert result.tool_calls == ["missing"]
    tool_message = next(m for m in result.messages if m.role == "tool")
    assert "unknown tool" in tool_message.content


def test_token_budget_stops_before_next_model_call() -> None:
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="1", name="echo", arguments={"text": "x"})],
                usage=Usage(prompt_tokens=100, completion_tokens=10),
            ),
            LLMResponse(content="should not be called"),
        ]
    )
    result = Agent(
        llm,
        _registry(),
        budget=Budget(max_steps=5, max_total_tokens=10),
    ).run("budget")

    assert result.stop_reason == "max_total_tokens"
    # The budget is checked before the tool call, so the pending tool is not run.
    assert result.steps == 1
    assert result.tool_calls == []
    assert len(llm.calls) == 1


def test_llm_exception_becomes_a_result_not_a_crash() -> None:
    result = Agent(FakeLLM([]), _registry()).run("no script")
    assert not result.ok
    assert result.stop_reason == "llm_error"
    assert "FakeLLM ran out" in (result.error or "")


def test_trace_contains_model_and_tool_spans(tmp_path) -> None:
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(path)
    agent = Agent(
        FakeLLM(
            [
                _call("echo", {"text": "hi"}),
                LLMResponse(content="done"),
            ]
        ),
        _registry(),
        tracer=tracer,
        budget=Budget(max_steps=3),
    )
    agent.run("trace me")
    tracer.close()

    records = [json.loads(line) for line in path.read_text().splitlines()]
    names = [record["name"] for record in records]
    assert "agent.run" in names
    assert "tool.echo" in names
    assert "event.agent.stop" in names
    tool_span = next(record for record in records if record["name"] == "tool.echo")
    assert tool_span["attrs"]["ok"] is True
    assert tool_span["attrs"]["arguments"] == {"text": "hi"}


def test_budget_checks() -> None:
    assert Budget(max_wall_s=0).check(Usage(), 0, 0.0) == "max_wall_time"
    assert Budget(max_tool_calls=1).check(Usage(), 1, 0.0) == "max_tool_calls"
    assert Budget(max_total_tokens=10).check(Usage(6, 4), 0, 0.0) == "max_total_tokens"
    assert Budget(max_cost_usd=0.0).check(Usage(1, 1), 0, 0.0) == "max_cost_usd"
    assert Budget().check(Usage(), 0, 0.0) is None
