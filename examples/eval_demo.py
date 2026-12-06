"""Offline eval + regression-gate demo.

The "good" agent answers correctly; the "bad" agent regresses on one case.
The gate still fails because a previously passing case now fails.

Run:
    python examples/eval_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from toolbox import build_registry  # noqa: E402

from miniagent import (  # noqa: E402
    Agent,
    Budget,
    EvalCase,
    FakeLLM,
    LLMResponse,
    ToolCall,
    compare_reports,
    run_suite,
)

CASES = [
    EvalCase(
        id="calc",
        task="请用计算器计算 12*(3+4)。",
        expect_contains=["84"],
        expect_tools=["calculator"],
        max_steps=3,
    ),
    EvalCase(
        id="words",
        task="统计 hello world hello 的单词数。",
        expect_contains=["2", "3"],
        expect_tools=["word_count"],
        max_steps=3,
    ),
]


def _script(case_id: str, *, regress: bool):
    if case_id == "calc":
        return [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="calculator",
                        arguments={"expression": "12*(3+4)"},
                    )
                ]
            ),
            LLMResponse(content="12*(3+4) = 84。"),
        ]
    final = "hello 出现了 1 次，共 3 个词。" if regress else "hello 出现了 2 次，共 3 个词。"
    return [
        LLMResponse(
            tool_calls=[
                ToolCall(id="c2", name="word_count", arguments={"text": "hello world hello"})
            ]
        ),
        LLMResponse(content=final),
    ]


def factory_for(regress: bool):
    def factory(case: EvalCase) -> Agent:
        return Agent(
            FakeLLM(_script(case.id, regress=regress)),
            build_registry(),
            budget=Budget(max_steps=3, max_total_tokens=10_000),
        )

    return factory


def main() -> None:
    out_dir = Path("runs")
    out_dir.mkdir(exist_ok=True)

    baseline = run_suite(factory_for(regress=False), CASES, k=2, trace_dir=out_dir / "eval-good")
    current = run_suite(factory_for(regress=True), CASES, k=2, trace_dir=out_dir / "eval-bad")

    (out_dir / "eval-baseline.json").write_text(
        json.dumps(baseline.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "eval-current.json").write_text(
        json.dumps(current.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ok, messages = compare_reports(baseline, current, max_drop=0.10)
    print(f"baseline pass_rate={baseline.pass_rate:.0%}")
    print(f"current  pass_rate={current.pass_rate:.0%}")
    for message in messages:
        print(f"  - {message}")
    print(f"\nregression gate: {'PASS' if ok else 'FAIL'} (CI would exit {0 if ok else 1})")


if __name__ == "__main__":
    main()
