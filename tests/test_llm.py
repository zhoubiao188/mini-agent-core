from __future__ import annotations

import pytest

from miniagent import FakeLLM, LLMResponse, Message, OpenAICompatibleLLM, ToolCall
from miniagent.llm import _message_to_dict


def test_fake_llm_records_calls() -> None:
    llm = FakeLLM([LLMResponse(content="ok")])
    response = llm.complete([Message(role="user", content="hi")], [])
    assert response.content == "ok"
    assert len(llm.calls) == 1
    assert llm.calls[0][0][0].content == "hi"


def test_tool_call_serialization_keeps_raw_arguments() -> None:
    message = Message(
        role="assistant",
        content="",
        tool_calls=[ToolCall(id="call_1", name="echo", arguments={"text": "hi"})],
    )
    payload = _message_to_dict(message)
    assert payload["role"] == "assistant"
    function = payload["tool_calls"][0]["function"]
    assert function["name"] == "echo"
    assert function["arguments"] == '{"text": "hi"}'


def test_raw_arguments_take_precedence() -> None:
    message = Message(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="call_1",
                name="echo",
                arguments={"text": "hi"},
                raw_arguments='{"text": "from-provider"}',
            )
        ],
    )
    assert _message_to_dict(message)["tool_calls"][0]["function"]["arguments"] == (
        '{"text": "from-provider"}'
    )


def test_tool_message_serialization() -> None:
    payload = _message_to_dict(
        Message(role="tool", content="x", tool_call_id="call_1", name="echo")
    )
    assert payload == {"role": "tool", "tool_call_id": "call_1", "content": "x"}


def test_openai_client_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAICompatibleLLM(api_key="")
