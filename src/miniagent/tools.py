"""Typed tools: schema generation, validation, timeouts and retries.

Design goals
------------
1. A tool is a plain Python function; no framework-specific base class.
2. JSON schema is derived from type hints so the model and the runtime agree.
3. Failures are *data* (``ToolOutcome``), not exceptions leaking into the loop.
4. A hung tool cannot hang the whole agent because every call has a deadline.
"""

from __future__ import annotations

import inspect
import json
import threading
import time
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, get_args, get_origin

from .types import ToolCall, ToolOutcome, ToolSpec

__all__ = [
    "Tool",
    "ToolArgumentError",
    "ToolRegistry",
    "ToolRetryableError",
    "tool",
]


class ToolArgumentError(ValueError):
    """Raised when the model supplies arguments that do not match the schema."""


class ToolRetryableError(RuntimeError):
    """Raise from a tool to request a retry (network blips, rate limits, ...)."""


_PRIMITIVES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
    type(None): "null",
}


def _annotation_to_schema(annotation: Any) -> tuple[dict[str, Any], bool]:
    """Convert a Python annotation into (JSON schema, nullable)."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}, False

    if annotation in _PRIMITIVES:
        return {"type": _PRIMITIVES[annotation]}, annotation is type(None)

    origin = get_origin(annotation)
    args = get_args(annotation)

    # Optional[X] / X | None
    if origin in (typing.Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        nullable = len(non_none) != len(args)
        if len(non_none) == 1:
            schema, _ = _annotation_to_schema(non_none[0])
            if nullable:
                return {"anyOf": [schema, {"type": "null"}]}, True
            return schema, False
        schemas = [_annotation_to_schema(a)[0] for a in non_none]
        if nullable:
            schemas.append({"type": "null"})
        return {"anyOf": schemas}, nullable

    if origin is Literal:
        values = list(args)
        kinds = {type(v) for v in values}
        if len(kinds) == 1 and next(iter(kinds)) in _PRIMITIVES:
            return {"type": _PRIMITIVES[next(iter(kinds))], "enum": values}, False
        return {"enum": values}, False

    if origin is list:
        item_schema = _annotation_to_schema(args[0])[0] if args else {}
        return {"type": "array", "items": item_schema}, False

    if origin is dict:
        value_schema = _annotation_to_schema(args[1])[0] if len(args) > 1 else {}
        return {"type": "object", "additionalProperties": value_schema}, False

    # Unknown annotation: accept anything rather than lying to the model.
    return {}, False


def _tool_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    signature = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # pragma: no cover - exotic forward refs
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in signature.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise TypeError(
                f"tool {fn.__name__!r} cannot use *args/**kwargs: the schema would be ambiguous"
            )
        annotation = hints.get(name, param.annotation)
        schema, nullable = _annotation_to_schema(annotation)
        if param.default is not inspect.Parameter.empty:
            default = param.default
            if isinstance(default, (str, int, float, bool)) or default is None:
                schema["default"] = default
        elif not nullable:
            required.append(name)
        if not schema:
            schema = {}
        schema["description"] = schema.get("description", f"Parameter {name}")
        properties[name] = schema

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _validate_arguments(name: str, arguments: dict[str, Any], schema: dict[str, Any]) -> None:
    if not isinstance(arguments, dict):
        raise ToolArgumentError(f"arguments for {name!r} must be an object")

    properties = schema.get("properties", {})
    unknown = set(arguments) - set(properties)
    if unknown:
        raise ToolArgumentError(f"unknown argument(s) for {name!r}: {sorted(unknown)}")
    missing = [key for key in schema.get("required", []) if key not in arguments]
    if missing:
        raise ToolArgumentError(f"missing argument(s) for {name!r}: {missing}")

    for key, value in arguments.items():
        _validate_value(f"{name}.{key}", value, properties[key])


def _validate_value(path: str, value: Any, schema: dict[str, Any]) -> None:
    if "anyOf" in schema:
        errors = []
        for option in schema["anyOf"]:
            try:
                _validate_value(path, value, option)
                return
            except ToolArgumentError as exc:
                errors.append(str(exc))
        raise ToolArgumentError(f"{path} does not match any allowed type: {errors}")

    if "enum" in schema and value not in schema["enum"]:
        raise ToolArgumentError(f"{path} must be one of {schema['enum']}, got {value!r}")

    expected = schema.get("type")
    if expected is None:
        return
    candidates = expected if isinstance(expected, list) else [expected]
    if any(_matches_type(value, kind) for kind in candidates):
        return
    raise ToolArgumentError(f"{path} must be {expected}, got {type(value).__name__}")


def _matches_type(value: Any, kind: str) -> bool:
    if kind == "null":
        return value is None
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "array":
        return isinstance(value, list)
    if kind == "object":
        return isinstance(value, dict)
    return True


def _render_result(value: Any, max_chars: int) -> str:
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text
    remaining = len(text) - max_chars
    return f"{text[:max_chars]}\n...[truncated {remaining} chars]"


@dataclass(frozen=True)
class Tool:
    """A callable tool plus the policy used to execute it."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any] = field(repr=False)
    timeout_s: float = 10.0
    retries: int = 1
    retry_backoff_s: float = 0.2
    max_output_chars: int = 8000

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.parameters)


def tool(
    description: str | Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    timeout_s: float = 10.0,
    retries: int = 1,
    retry_backoff_s: float = 0.2,
    max_output_chars: int = 8000,
) -> Any:
    """Decorator that turns a function into a :class:`Tool`.

    Can be used bare (``@tool``) or with options (``@tool("...", retries=2)``).
    """

    def decorate(fn: Callable[..., Any], desc: str | None = None) -> Tool:
        tool_name = name or fn.__name__
        if not tool_name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"invalid tool name: {tool_name!r}")
        schema = _tool_schema(fn)
        tool_description = desc or inspect.getdoc(fn) or f"Call {tool_name}"
        return Tool(
            name=tool_name,
            description=tool_description,
            parameters=schema,
            fn=fn,
            timeout_s=timeout_s,
            retries=max(0, retries),
            retry_backoff_s=max(0.0, retry_backoff_s),
            max_output_chars=max(200, max_output_chars),
        )

    if callable(description):
        return decorate(description)
    return lambda fn: decorate(fn, description)  # type: ignore[arg-type,return-value]


class ToolRegistry:
    """Name -> Tool lookup with a single, observable execution path."""

    def __init__(self, tools: typing.Iterable[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for item in tools or ():
            self.add(item)

    def add(self, item: Tool) -> None:
        if item.name in self._tools:
            raise ValueError(f"duplicate tool name: {item.name}")
        self._tools[item.name] = item

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [item.spec for item in self._tools.values()]

    def execute(self, call: ToolCall, timeout_s: float | None = None) -> ToolOutcome:
        """Execute ``call`` and never raise for tool-level failures."""
        started = time.monotonic()
        item = self._tools.get(call.name)
        if item is None:
            return ToolOutcome(
                ok=False,
                error=f"unknown tool {call.name!r}; available: {sorted(self._tools)}",
                duration_ms=(time.monotonic() - started) * 1000,
            )

        try:
            _validate_arguments(item.name, call.arguments, item.parameters)
        except ToolArgumentError as exc:
            return ToolOutcome(
                ok=False,
                error=str(exc),
                duration_ms=(time.monotonic() - started) * 1000,
            )

        timeout = item.timeout_s if timeout_s is None else max(0.01, timeout_s)
        attempts = 0
        last: ToolOutcome | None = None

        for attempt in range(1, item.retries + 2):
            attempts = attempt
            result = self._run_once(item, call.arguments, timeout, attempt)
            result.attempts = attempts
            result.duration_ms = (time.monotonic() - started) * 1000
            last = result
            if result.ok or not result.retryable or attempt > item.retries:
                break
            time.sleep(min(item.retry_backoff_s * (2 ** (attempt - 1)), 2.0))

        assert last is not None
        return last

    @staticmethod
    def _run_once(
        item: Tool, arguments: dict[str, Any], timeout: float, attempt: int
    ) -> ToolOutcome:
        box: dict[str, Any] = {}

        def target() -> None:
            try:
                box["value"] = item.fn(**arguments)
            except BaseException as exc:  # noqa: BLE001 - transported to caller
                box["error"] = exc

        thread = threading.Thread(target=target, name=f"tool-{item.name}-{attempt}", daemon=True)
        thread.start()
        thread.join(timeout)

        if thread.is_alive():
            return ToolOutcome(
                ok=False,
                error=f"tool {item.name!r} timed out after {timeout:.2f}s",
                retryable=True,
            )
        if "error" in box:
            exc = box["error"]
            return ToolOutcome(
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                retryable=isinstance(exc, ToolRetryableError),
            )
        return ToolOutcome(
            ok=True,
            content=_render_result(box.get("value"), item.max_output_chars),
        )
