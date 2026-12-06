from __future__ import annotations

import json

import pytest

from miniagent import (
    Agent,
    Budget,
    EvalCase,
    FakeLLM,
    LLMResponse,
    ToolCall,
    ToolRegistry,
    compare_reports,
    load_cases,
    run_suite,
    tool,
)


@tool("Echo the input text.")
def echo(text: str) -> str:
    return text


def _factory(answer: str, *, use_tool: bool = True):
    def factory(case: EvalCase) -> Agent:
        if use_tool:
            responses = [
                LLMResponse(
                    tool_calls=[ToolCall(id="1", name="echo", arguments={"text": "hi"})]
                ),
                LLMResponse(content=answer),
            ]
        else:
            responses = [LLMResponse(content=answer)]
        return Agent(
            FakeLLM(responses),
            ToolRegistry([echo]),
            budget=Budget(max_steps=2, max_total_tokens=10_000),
        )

    return factory


def test_eval_suite_passes_and_reports_trials() -> None:
    case = EvalCase(
        id="echo",
        task="say hi",
        expect_contains=["hi"],
        expect_tools=["echo"],
        max_steps=2,
    )
    report = run_suite(_factory("hi"), [case], k=2)

    assert report.pass_rate == 1.0
    assert report.cases[0].pass_at_k
    assert report.cases[0].pass_all_k
    assert len(report.cases[0].trials) == 2


def test_eval_detects_wrong_answer_and_missing_tool() -> None:
    case = EvalCase(
        id="echo",
        task="say hi",
        expect_contains=["hi"],
        expect_tools=["echo"],
    )
    wrong_answer = run_suite(_factory("bye"), [case])
    assert wrong_answer.pass_rate == 0.0
    assert "answer missing 'hi'" in wrong_answer.cases[0].trials[0].failures

    no_tool = run_suite(_factory("hi", use_tool=False), [case])
    assert no_tool.pass_rate == 0.0
    assert any("was not called" in failure for failure in no_tool.cases[0].trials[0].failures)


def test_compare_reports_flags_regression() -> None:
    case = EvalCase(id="echo", task="say hi", expect_contains=["hi"])
    baseline = run_suite(_factory("hi"), [case])
    current = run_suite(_factory("bye"), [case])

    ok, messages = compare_reports(baseline, current)
    assert not ok
    assert any("regressed" in message for message in messages)


def test_case_regression_fails_even_inside_rate_tolerance() -> None:
    baseline = {
        "pass_rate": 1.0,
        "cases": [
            {"case_id": f"case-{i}", "pass_at_k": True} for i in range(25)
        ],
    }
    current_cases = [{"case_id": f"case-{i}", "pass_at_k": True} for i in range(25)]
    current_cases[7]["pass_at_k"] = False
    current = {"pass_rate": 24 / 25, "cases": current_cases}

    ok, messages = compare_reports(baseline, current, max_drop=0.10)
    assert not ok
    assert any("case-7" in message for message in messages)


def test_disappearing_case_is_a_failure() -> None:
    baseline = {"pass_rate": 1.0, "cases": [{"case_id": "a", "pass_at_k": True}]}
    current = {"pass_rate": 1.0, "cases": []}
    ok, messages = compare_reports(baseline, current)
    assert not ok
    assert any("disappeared" in message for message in messages)


def test_load_cases_and_duplicate_validation(tmp_path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        json.dumps({"id": "a", "task": "do a", "expect_contains": ["x"]}) + "\n\n",
        encoding="utf-8",
    )
    cases = load_cases(path)
    assert cases[0].id == "a"
    assert cases[0].expect_contains == ["x"]

    path.write_text(
        "\n".join(
            [
                json.dumps({"id": "a", "task": "first"}),
                json.dumps({"id": "a", "task": "second"}),
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)


def test_invalid_case_line_has_location(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        load_cases(path)
