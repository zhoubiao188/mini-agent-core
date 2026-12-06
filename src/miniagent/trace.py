"""Structured tracing: one JSON line per span, replayable offline.

The important property is not "pretty logs" but a complete, machine-readable
record of every model call and tool call, including latency, token usage and
the exact arguments.  That is what makes incident review and regression tests
possible.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class Span:
    """Handle returned by :meth:`Tracer.span` so callers can enrich it."""

    tracer: Tracer
    name: str
    span_id: str
    parent_id: str | None
    started_at: str
    started_monotonic: float
    attrs: dict[str, Any] = field(default_factory=dict)

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)


class Tracer:
    """Writes newline-delimited JSON spans.

    ``path=None`` gives a no-op tracer: tracing is always cheap enough to leave
    enabled in tests and examples.
    """

    def __init__(self, path: str | Path | None = None, *, echo: bool = False) -> None:
        self.trace_id = uuid.uuid4().hex[:12]
        self.path = Path(path) if path is not None else None
        self.echo = echo
        self._lock = threading.Lock()
        self._stack: list[str] = []
        self._file = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("w", encoding="utf-8")

    @classmethod
    def null(cls) -> Tracer:
        return cls(None)

    @property
    def enabled(self) -> bool:
        return self._file is not None

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        span = Span(
            tracer=self,
            name=name,
            span_id=uuid.uuid4().hex[:8],
            parent_id=self._stack[-1] if self._stack else None,
            started_at=_now_iso(),
            started_monotonic=time.monotonic(),
            attrs=dict(attrs),
        )
        self._stack.append(span.span_id)
        status = "ok"
        error = None
        try:
            yield span
        except Exception as exc:
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._stack.pop()
            self._write(
                {
                    "ts": span.started_at,
                    "trace_id": self.trace_id,
                    "span_id": span.span_id,
                    "parent_id": span.parent_id,
                    "name": span.name,
                    "duration_ms": round((time.monotonic() - span.started_monotonic) * 1000, 3),
                    "status": status,
                    "error": error,
                    "attrs": _safe(span.attrs),
                }
            )

    def event(self, event: str, **attrs: Any) -> None:
        """A point-in-time record, used for stop reasons and budget checks."""
        self._write(
            {
                "ts": _now_iso(),
                "trace_id": self.trace_id,
                "span_id": None,
                "parent_id": self._stack[-1] if self._stack else None,
                "name": f"event.{event}",
                "duration_ms": 0.0,
                "status": "ok",
                "error": None,
                "attrs": _safe(attrs),
            }
        )

    def close(self) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None

    def __enter__(self) -> Tracer:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _write(self, record: dict[str, Any]) -> None:
        if self._file is None:
            return
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()
        if self.echo:
            print(line)


def _safe(value: Any) -> Any:
    """Best-effort JSON-safe conversion for arbitrary span attributes."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        if isinstance(value, dict):
            return {str(k): _safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_safe(v) for v in value]
        return str(value)
