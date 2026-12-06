"""Offline demo: no API key, deterministic model, real loop and real trace.

Run:
    python examples/demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running as a plain script from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from toolbox import build_registry  # noqa: E402

from miniagent import Agent, Budget, FakeLLM, LLMResponse, ToolCall, Tracer, Usage  # noqa: E402


def main() -> None:
    scripted = FakeLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="calculator",
                        arguments={"expression": "12*(3+4)"},
                    )
                ],
                usage=Usage(prompt_tokens=180, completion_tokens=24),
            ),
            LLMResponse(
                content="12*(3+4) = 84。",
                usage=Usage(prompt_tokens=240, completion_tokens=12),
            ),
        ]
    )

    trace_path = Path("runs/demo.jsonl")
    with Tracer(trace_path) as tracer:
        agent = Agent(
            scripted,
            build_registry(),
            budget=Budget(max_steps=4, max_total_tokens=10_000),
            tracer=tracer,
        )
        result = agent.run("请用计算器计算 12*(3+4)，然后告诉我结果。")

    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    print(f"\nJSONL trace: {trace_path} ({sum(1 for _ in trace_path.open())} spans)")


if __name__ == "__main__":
    main()
