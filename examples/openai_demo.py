"""Real-model demo (requires an OpenAI-compatible endpoint).

    export OPENAI_API_KEY=...
    export OPENAI_BASE_URL=https://api.openai.com/v1   # optional
    export OPENAI_MODEL=gpt-4o-mini                    # optional
    python examples/openai_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from toolbox import build_registry  # noqa: E402

from miniagent import Agent, Budget, OpenAICompatibleLLM, Tracer  # noqa: E402


def main() -> None:
    try:
        llm = OpenAICompatibleLLM()
    except ValueError as exc:
        print(f"skip: {exc}")
        print("Set OPENAI_API_KEY to run this demo.")
        return

    trace_path = Path("runs/openai-demo.jsonl")
    with Tracer(trace_path) as tracer:
        agent = Agent(
            llm,
            build_registry(),
            budget=Budget(
                max_steps=6,
                max_total_tokens=20_000,
                max_cost_usd=0.05,
                max_wall_s=90,
            ),
            tracer=tracer,
        )
        result = agent.run(
            "请先获取当前 UTC 时间，再用计算器计算 2026 的平方。分两点回答。"
        )

    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    print(f"\nJSONL trace: {trace_path}")


if __name__ == "__main__":
    main()
