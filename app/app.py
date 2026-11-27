"""Evaluator entry point: python3 /app/app.py --input-image <path>."""

from __future__ import annotations

import sys
from pathlib import Path

# The evaluator runs this file directly. Add its parent directory so that the
# sibling `app/` package is importable both in the Docker image and locally.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.contract import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
