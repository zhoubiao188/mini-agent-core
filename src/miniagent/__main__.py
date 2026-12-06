"""CLI entry point: ``python -m miniagent compare baseline.json current.json``."""

from __future__ import annotations

import sys

from .evals import _main

if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main())
