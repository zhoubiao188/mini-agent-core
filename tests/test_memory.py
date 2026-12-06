from __future__ import annotations

from miniagent import ConversationMemory, Message, ToolCall


def test_prunes_old_rounds_into_summary() -> None:
    memory = ConversationMemory(
        "system prompt",
        max_chars=500,
        keep_rounds=2,
        summarizer=lambda text: "S",
    )
    for index in range(5):
        memory.add_user(f"user {index} " + "u" * 100)
        memory.add_assistant("assistant " + "a" * 100)

    assert memory.round_count == 2
    assert memory.summary
    messages = memory.messages()
    assert messages[0].role == "system"
    assert messages[0].content == "system prompt"
    assert messages[1].role == "system"
    assert "压缩摘要" in messages[1].content


def test_tool_call_pairs_are_never_split() -> None:
    memory = ConversationMemory(
        "sys",
        max_chars=300,
        keep_rounds=1,
        summarizer=lambda text: "S",
    )
    for index in range(4):
        memory.add_user(f"round {index} " + "u" * 120)
        memory.add_assistant(
            "working",
            [ToolCall(id=str(index), name="echo", arguments={"text": "x"})],
        )
        memory.add_tool(
            Message(role="tool", content="x", tool_call_id=str(index), name="echo")
        )
        memory.add_assistant("done " + "a" * 80)

    messages = memory.messages()
    for position, message in enumerate(messages):
        if message.role != "tool":
            continue
        previous = messages[position - 1]
        assert previous.role == "assistant"
        assert any(call.id == message.tool_call_id for call in previous.tool_calls)


def test_last_assistant_content() -> None:
    memory = ConversationMemory()
    memory.add_user("hi")
    memory.add_assistant("first")
    memory.add_user("again")
    memory.add_assistant("second")
    assert memory.last_assistant_content() == "second"


def test_summary_is_capped() -> None:
    memory = ConversationMemory(
        "sys",
        max_chars=200,
        keep_rounds=1,
        summary_max_chars=200,
        summarizer=lambda text: "X" * 500,
    )
    for _ in range(5):
        memory.add_user("u" * 100)
        memory.add_assistant("a" * 100)
    assert len(memory.summary) <= 200
