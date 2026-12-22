"""Pytest-free smoke test runner (uses only NumPy + standard library)."""
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_smoke  # noqa: E402


def main() -> int:
    failed = 0
    tests = [(n, getattr(test_smoke, n)) for n in sorted(dir(test_smoke)) if n.startswith("test_")]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} smoke tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
