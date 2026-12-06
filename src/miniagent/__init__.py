"""mini-agent-core: a small, observable, testable AI agent runtime."""

from .agent import DEFAULT_SYSTEM_PROMPT, Agent, AgentResult
from .budget import Budget, CostModel
from .evals import (
    CaseReport,
    EvalCase,
    EvalReport,
    TrialResult,
    compare_reports,
    load_cases,
    run_case,
    run_suite,
)
from .llm import FakeLLM, OpenAICompatibleLLM
from .memory import ConversationMemory
from .tools import Tool, ToolArgumentError, ToolRegistry, ToolRetryableError, tool
from .trace import Tracer
from .types import LLM, LLMResponse, Message, ToolCall, ToolOutcome, ToolSpec, Usage

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentResult",
    "Budget",
    "CaseReport",
    "ConversationMemory",
    "CostModel",
    "DEFAULT_SYSTEM_PROMPT",
    "EvalCase",
    "EvalReport",
    "FakeLLM",
    "LLM",
    "LLMResponse",
    "Message",
    "OpenAICompatibleLLM",
    "Tool",
    "ToolArgumentError",
    "ToolCall",
    "ToolOutcome",
    "ToolRegistry",
    "ToolRetryableError",
    "ToolSpec",
    "Tracer",
    "TrialResult",
    "Usage",
    "compare_reports",
    "load_cases",
    "run_case",
    "run_suite",
    "tool",
]
