from __future__ import annotations

import time
from typing import Literal

import pytest

from miniagent import (
    ToolArgumentError,
    ToolCall,
    ToolRegistry,
    ToolRetryableError,
    tool,
)
from miniagent.tools import _validate_arguments


@tool("Add two integers.")
def add(a: int, b: int = 2) -> int:
    return a + b


def test_schema_generation_marks_required_and_defaults() -> None:
    schema = add.parameters
    assert schema["required"] == ["a"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["a"]["type"] == "integer"
    assert schema["properties"]["b"]["default"] == 2


def test_optional_and_literal_annotations() -> None:
    @tool
    def greet(name: str | None = None, mode: Literal["short", "long"] = "short") -> str:
        return f"{mode}:{name}"

    props = greet.parameters["properties"]
    assert greet.parameters["required"] == []
    assert props["name"]["anyOf"][0] == {"type": "string"}
    assert props["mode"]["enum"] == ["short", "long"]


def test_execute_success_and_defaults() -> None:
    registry = ToolRegistry([add])
    outcome = registry.execute(ToolCall(id="1", name="add", arguments={"a": 3}))
    assert outcome.ok
    assert outcome.content == "5"
    assert outcome.attempts == 1


def test_validation_rejects_missing_unknown_and_wrong_types() -> None:
    registry = ToolRegistry([add])

    missing = registry.execute(ToolCall(id="1", name="add", arguments={"b": 1}))
    assert not missing.ok and "missing" in (missing.error or "")

    unknown = registry.execute(ToolCall(id="1", name="add", arguments={"a": 1, "z": 2}))
    assert not unknown.ok and "unknown" in (unknown.error or "")

    bool_as_int = registry.execute(ToolCall(id="1", name="add", arguments={"a": True}))
    assert not bool_as_int.ok and "integer" in (bool_as_int.error or "")


def test_unknown_tool_is_data_not_exception() -> None:
    outcome = ToolRegistry([add]).execute(ToolCall(id="1", name="nope", arguments={}))
    assert not outcome.ok
    assert "unknown tool" in (outcome.error or "")


def test_retryable_error_is_retried_then_succeeds() -> None:
    calls = {"n": 0}

    @tool("flaky", retries=2, retry_backoff_s=0)
    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ToolRetryableError("temporary")
        return "ok"

    outcome = ToolRegistry([flaky]).execute(ToolCall(id="1", name="flaky", arguments={}))
    assert outcome.ok
    assert calls["n"] == 3
    assert outcome.attempts == 3


def test_non_retryable_error_is_not_retried() -> None:
    calls = {"n": 0}

    @tool("bad", retries=3, retry_backoff_s=0)
    def bad() -> str:
        calls["n"] += 1
        raise ValueError("permanent")

    outcome = ToolRegistry([bad]).execute(ToolCall(id="1", name="bad", arguments={}))
    assert not outcome.ok
    assert calls["n"] == 1
    assert outcome.attempts == 1
    assert "ValueError" in (outcome.error or "")


def test_timeout_returns_retryable_error() -> None:
    @tool("slow", timeout_s=0.05, retries=0)
    def slow() -> str:
        time.sleep(0.3)
        return "late"

    outcome = ToolRegistry([slow]).execute(ToolCall(id="1", name="slow", arguments={}))
    assert not outcome.ok
    assert outcome.retryable
    assert "timed out" in (outcome.error or "")


def test_large_output_is_truncated() -> None:
    @tool("big", max_output_chars=200)
    def big() -> str:
        return "x" * 500

    outcome = ToolRegistry([big]).execute(ToolCall(id="1", name="big", arguments={}))
    assert outcome.ok
    assert "truncated 300 chars" in outcome.content
    assert len(outcome.content) < 260


def test_duplicate_tool_names_are_rejected() -> None:
    with pytest.raises(ValueError):
        ToolRegistry([add, add])


def test_validation_helper_reports_path() -> None:
    with pytest.raises(ToolArgumentError, match="add.a"):
        _validate_arguments("add", {"a": "3"}, add.parameters)
