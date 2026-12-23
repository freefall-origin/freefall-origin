"""Command line interface for FFL v0.1.

Examples:
    python lang/ffl.py check lang/examples/rhem_f.ffl
    python lang/ffl.py compile lang/examples/rhem_f.ffl --out build/rhem_f.py --manifest build/rhem_f.json
    python lang/ffl.py resources lang/examples/rhem_f.ffl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .compiler import CompileError, compile_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ffl", description="FFL v0.1 compiler (FreeFall Language prototype)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("check", "resources", "compile"):
        p = sub.add_parser(name)
        p.add_argument("source")
        if name == "compile":
            p.add_argument("--out", required=True, help="output generated Python module path")
            p.add_argument("--manifest", default=None, help="optional output resource manifest JSON path")
    args = parser.parse_args(argv)
    try:
        result = compile_file(args.source)
    except CompileError as exc:
        print(f"ffl: compile error: {exc}", file=sys.stderr)
        return 2
    if args.cmd == "check":
        print(f"ok: {result.source_name} ({result.manifest['version']})")
        print(f"tables={len(result.manifest['tables'])} parameters={result.manifest['parameters']} model_bytes={result.manifest['model_bytes']}")
        for fname, fn in result.manifest["functions"].items():
            print(f"  {fname}: {fn['args']} -> {fn['return']} ops={[o['op'] for o in fn['ops']]}")
        return 0
    if args.cmd == "resources":
        print(result.manifest_json)
        return 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.python_source, encoding="utf-8")
    print(f"wrote {out}")
    if args.manifest:
        mp = Path(args.manifest)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(result.manifest_json, encoding="utf-8")
        print(f"wrote {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
