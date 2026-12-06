"""A tiny eval harness: cases in JSONL, reports as JSON, regression gate in CI.

It is intentionally boring: no hosted service, no database.  The same runner
works with a real LLM or a scripted ``FakeLLM``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .agent import Agent, AgentResult
from .trace import Tracer

__all__ = [
    "CaseReport",
    "EvalCase",
    "EvalReport",
    "TrialResult",
    "compare_reports",
    "load_cases",
    "run_case",
    "run_suite",
]


@dataclass
class EvalCase:
    id: str
    task: str
    expect_contains: list[str] = field(default_factory=list)
    expect_tools: list[str] = field(default_factory=list)
    expect_stop_reason: str = "final"
    max_steps: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalCase:
        if not data.get("id") or not data.get("task"):
            raise ValueError("each eval case needs non-empty 'id' and 'task'")
        return cls(
            id=str(data["id"]),
            task=str(data["task"]),
            expect_contains=[str(item) for item in data.get("expect_contains", [])],
            expect_tools=[str(item) for item in data.get("expect_tools", [])],
            expect_stop_reason=str(data.get("expect_stop_reason", "final")),
            max_steps=int(data["max_steps"]) if data.get("max_steps") is not None else None,
        )


@dataclass
class TrialResult:
    ok: bool
    failures: list[str]
    answer: str
    stop_reason: str
    steps: int
    duration_ms: float
    trace_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "failures": self.failures,
            "answer": self.answer,
            "stop_reason": self.stop_reason,
            "steps": self.steps,
            "duration_ms": round(self.duration_ms, 3),
            "trace_id": self.trace_id,
        }


@dataclass
class CaseReport:
    case_id: str
    pass_at_k: bool
    pass_all_k: bool
    trials: list[TrialResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "pass_at_k": self.pass_at_k,
            "pass_all_k": self.pass_all_k,
            "trials": [trial.to_dict() for trial in self.trials],
        }


@dataclass
class EvalReport:
    cases: list[CaseReport]
    k: int
    started_at: str
    duration_ms: float

    @property
    def pass_rate(self) -> float:
        if not self.cases:
            return 0.0
        return sum(1 for case in self.cases if case.pass_at_k) / len(self.cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "started_at": self.started_at,
            "duration_ms": round(self.duration_ms, 3),
            "pass_rate": round(self.pass_rate, 4),
            "cases": [case.to_dict() for case in self.cases],
        }


def load_cases(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                case = EvalCase.from_dict(json.loads(line))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if case.id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate case id {case.id!r}")
            seen.add(case.id)
            cases.append(case)
    if not cases:
        raise ValueError(f"{path}: no eval cases found")
    return cases


def _check(case: EvalCase, result: AgentResult) -> list[str]:
    failures: list[str] = []
    if result.stop_reason != case.expect_stop_reason:
        failures.append(f"stop_reason={result.stop_reason}, want {case.expect_stop_reason}")
    for needle in case.expect_contains:
        if needle not in result.answer:
            failures.append(f"answer missing {needle!r}")
    for tool_name in case.expect_tools:
        if tool_name not in result.tool_calls:
            failures.append(f"tool {tool_name!r} was not called")
    if case.max_steps is not None and result.steps > case.max_steps:
        failures.append(f"used {result.steps} steps, limit {case.max_steps}")
    return failures


def run_case(
    agent_factory: Callable[[EvalCase], Agent],
    case: EvalCase,
    *,
    k: int = 1,
    trace_dir: str | Path | None = None,
) -> CaseReport:
    if k < 1:
        raise ValueError("k must be >= 1")
    trials: list[TrialResult] = []
    for trial_index in range(k):
        tracer = Tracer.null()
        if trace_dir is not None:
            tracer = Tracer(Path(trace_dir) / f"{case.id}-{trial_index}.jsonl")
        try:
            agent = agent_factory(case)
            agent.tracer = tracer
            started = time.monotonic()
            try:
                result = agent.run(case.task)
                failures = _check(case, result)
            except Exception as exc:  # noqa: BLE001 - a crashing case is a failure
                result = AgentResult(
                    answer="",
                    stop_reason="exception",
                    steps=0,
                    error=f"{type(exc).__name__}: {exc}",
                )
                failures = [f"exception: {result.error}"]
            duration = (time.monotonic() - started) * 1000
            trials.append(
                TrialResult(
                    ok=not failures,
                    failures=failures,
                    answer=result.answer,
                    stop_reason=result.stop_reason,
                    steps=result.steps,
                    duration_ms=duration,
                    trace_id=tracer.trace_id,
                )
            )
        finally:
            tracer.close()
    return CaseReport(
        case_id=case.id,
        pass_at_k=any(trial.ok for trial in trials),
        pass_all_k=all(trial.ok for trial in trials),
        trials=trials,
    )


def run_suite(
    agent_factory: Callable[[EvalCase], Agent],
    cases: Iterable[EvalCase],
    *,
    k: int = 1,
    trace_dir: str | Path | None = None,
) -> EvalReport:
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.monotonic()
    reports = [
        run_case(agent_factory, case, k=k, trace_dir=trace_dir) for case in cases
    ]
    return EvalReport(
        cases=reports,
        k=k,
        started_at=started_at,
        duration_ms=(time.monotonic() - started) * 1000,
    )


def compare_reports(
    baseline: EvalReport | dict[str, Any],
    current: EvalReport | dict[str, Any],
    *,
    max_drop: float = 0.05,
) -> tuple[bool, list[str]]:
    """Compare a baseline with a new run.

    Returns ``(ok, messages)``.  A case that passed before and fails now is a
    regression even when the overall pass rate stays inside ``max_drop``.
    """
    base = baseline.to_dict() if isinstance(baseline, EvalReport) else baseline
    curr = current.to_dict() if isinstance(current, EvalReport) else current

    messages: list[str] = []
    base_rate = float(base.get("pass_rate", 0.0))
    curr_rate = float(curr.get("pass_rate", 0.0))
    ok = curr_rate >= base_rate - max_drop
    if not ok:
        messages.append(
            f"pass_rate dropped {base_rate:.2%} -> {curr_rate:.2%} "
            f"(tolerance {max_drop:.2%})"
        )

    base_cases = {case["case_id"]: case for case in base.get("cases", [])}
    curr_cases = {case["case_id"]: case for case in curr.get("cases", [])}
    for case_id, old in base_cases.items():
        new = curr_cases.get(case_id)
        if new is None:
            ok = False
            messages.append(f"case {case_id!r} disappeared")
        elif old.get("pass_at_k") and not new.get("pass_at_k"):
            ok = False
            messages.append(f"case {case_id!r} regressed: pass -> fail")
    if not messages:
        messages.append("no regression detected")
    return ok, messages


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="mini-agent eval utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)

    compare = subparsers.add_parser("compare", help="fail if a report regressed")
    compare.add_argument("baseline")
    compare.add_argument("current")
    compare.add_argument("--max-drop", type=float, default=0.05)

    args = parser.parse_args(argv)
    if args.command == "compare":
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        current = json.loads(Path(args.current).read_text(encoding="utf-8"))
        ok, messages = compare_reports(baseline, current, max_drop=args.max_drop)
        for message in messages:
            print(("OK   " if ok else "FAIL ") + message)
        return 0 if ok else 1
    return 2
