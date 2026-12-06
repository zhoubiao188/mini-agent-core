"""Run budgets: hard stops for steps, tokens, money and wall-clock time."""

from __future__ import annotations

from dataclasses import dataclass

from .types import Usage

__all__ = ["Budget", "CostModel", "DEFAULT_COST_MODEL"]


@dataclass(frozen=True)
class CostModel:
    """USD price per one million tokens. Example values, not a price list."""

    input_per_mtok: float = 0.15
    output_per_mtok: float = 0.60

    def cost(self, usage: Usage) -> float:
        return (
            usage.prompt_tokens * self.input_per_mtok
            + usage.completion_tokens * self.output_per_mtok
        ) / 1_000_000


#: Deliberately conservative placeholder; always pass the real prices for your
#: provider/model when cost is used as a production guardrail.
DEFAULT_COST_MODEL = CostModel()


@dataclass
class Budget:
    max_steps: int = 8
    max_total_tokens: int = 100_000
    max_cost_usd: float | None = None
    max_wall_s: float = 120.0
    max_tool_calls: int = 16
    max_consecutive_tool_errors: int = 3
    max_repeated_calls: int = 3
    cost_model: CostModel = DEFAULT_COST_MODEL

    def check(self, usage: Usage, tool_calls: int, elapsed_s: float) -> str | None:
        """Return a stop reason when a budget is exhausted, otherwise ``None``."""
        if elapsed_s >= self.max_wall_s:
            return "max_wall_time"
        if usage.total_tokens >= self.max_total_tokens:
            return "max_total_tokens"
        if self.max_cost_usd is not None:
            if self.cost_model.cost(usage) >= self.max_cost_usd:
                return "max_cost_usd"
        if tool_calls >= self.max_tool_calls:
            return "max_tool_calls"
        return None
