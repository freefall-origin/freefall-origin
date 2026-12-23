"""Convenience launcher: python lang/ffl.py <command> ... (no install needed)."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from fflang.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
