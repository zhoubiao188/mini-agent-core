"""Run the JSONL eval suite against a real model and gate on regressions.

First run creates a baseline; later runs compare against it.

    python examples/run_evals_openai.py
    # CI: non-zero exit when pass rate drops or a case regresses
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from toolbox import build_registry  # noqa: E402

from miniagent import (  # noqa: E402
    Agent,
    Budget,
    EvalCase,
    OpenAICompatibleLLM,
    compare_reports,
    load_cases,
    run_suite,
)


def main() -> int:
    cases = load_cases(ROOT / "datasets" / "smoke.jsonl")
    llm = OpenAICompatibleLLM()

    def factory(case: EvalCase) -> Agent:
        return Agent(
            llm,
            build_registry(),
            budget=Budget(max_steps=6, max_total_tokens=20_000, max_cost_usd=0.05),
        )

    report = run_suite(factory, cases, k=2, trace_dir=ROOT / "runs" / "eval-openai")
    out = ROOT / "runs" / "eval-openai-current.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    baseline_path = ROOT / "runs" / "eval-openai-baseline.json"
    print(f"pass_rate={report.pass_rate:.0%} report={out}")
    if not baseline_path.exists():
        baseline_path.write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"baseline created: {baseline_path}")
        return 0

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    ok, messages = compare_reports(baseline, report, max_drop=0.05)
    for message in messages:
        print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
