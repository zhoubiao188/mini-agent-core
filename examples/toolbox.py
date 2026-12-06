"""Demo tools shared by the examples (and safe to run locally)."""

from __future__ import annotations

import ast
import operator
from datetime import datetime, timezone
from typing import Literal

from miniagent import ToolRegistry, tool

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsupported expression: {ast.dump(node)[:80]}")


@tool("Safely evaluate a basic arithmetic expression, e.g. '12*(3+4)'.")
def calculator(expression: str) -> str:
    value = _eval_node(ast.parse(expression, mode="eval"))
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{value}"


@tool("Count total words and unique words in a text.")
def word_count(text: str) -> dict[str, int]:
    words = text.split()
    return {"words": len(words), "unique": len(set(words))}


@tool("Return the current time in UTC or local timezone.")
def current_time(tz: Literal["utc", "local"] = "utc") -> str:
    now = datetime.now(timezone.utc) if tz == "utc" else datetime.now().astimezone()
    return now.isoformat(timespec="seconds")


def build_registry() -> ToolRegistry:
    return ToolRegistry([calculator, word_count, current_time])
