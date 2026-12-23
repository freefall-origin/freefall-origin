"""FFL — FreeFall Language v0.1 (exploratory architecture DSL compiler).

Public API:
    compile_source(source, filename="<ffl>") -> CompilationResult
    compile_file(path) -> CompilationResult
    load_compiled(result) -> module
    CompileError

FFL v0.1 is a restricted Python-subset surface language with its own shape/type
checker, static resource manifest, and standalone Python/NumPy code generator.
See lang/SPEC.md and lang/README.md. It is an enabler prototype, not evidence
of resource savings or frontier capability.
"""
from __future__ import annotations

import ast
import json
import types
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__version__ = "0.1.0"
LANGUAGE = "ffl"

RUNTIME_BUILTINS = (
    "phase_kernel", "field_recall", "wta_logits", "matmul", "transpose",
    "cos", "relu", "mean", "sum", "argmax",
)
_DTYPE_BYTES = {"f32": 4, "i64": 8}


class CompileError(Exception):
    """Raised for syntax outside FFL v0.1 or any static type/shape error."""


@dataclass(frozen=True)
class TensorType:
    dtype: str
    shape: tuple[int, ...]

    def scalar(self) -> bool:
        return len(self.shape) == 0

    def as_dict(self) -> dict:
        return {"dtype": self.dtype, "shape": list(self.shape)}

    def describe(self) -> str:
        if not self.shape:
            return self.dtype
        return f"{self.dtype}[{', '.join(str(s) for s in self.shape)}]"


@dataclass
class Value:
    type: TensorType
    int_const: int | None = None


@dataclass
class CompilationResult:
    source_name: str
    python_source: str
    manifest: dict
    compiled: Any = None

    @property
    def manifest_json(self) -> str:
        return json.dumps(self.manifest, indent=2)


def _prod(shape: tuple[int, ...]) -> int:
    p = 1
    for s in shape:
        p *= int(s)
    return p


def _type_from_annotation(node: ast.AST, shapes: dict[str, int]) -> TensorType:
    if isinstance(node, ast.Name) and node.id in ("f32", "i64"):
        return TensorType(node.id, ())
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in ("f32", "i64"):
        dtype = node.value.id
        elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        dims: list[int] = []
        for e in elts:
            if isinstance(e, ast.Constant) and isinstance(e.value, int):
                dims.append(int(e.value))
            elif isinstance(e, ast.Name) and e.id in shapes:
                dims.append(int(shapes[e.id]))
            else:
                raise CompileError(f"unsupported dimension expression in type annotation: {ast.dump(e)}")
        return TensorType(dtype, tuple(dims))
    raise CompileError(f"unsupported type annotation: {ast.dump(node)}")


def _check_supported_function_body(fn: ast.FunctionDef) -> None:
    for stmt in fn.body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Return)):
            continue
        raise CompileError(
            f"FFL v0.1 supports straight-line kernels (Assign/AnnAssign/Return) only; "
            f"found {type(stmt).__name__} in {fn.name}"
        )
    if not fn.body or not isinstance(fn.body[-1], ast.Return):
        raise CompileError(f"function {fn.name} must end with a return statement")


class _TypeChecker:
    def __init__(self, shapes: dict[str, int]):
        self.shapes = shapes
        self.ops: list[dict] = []

    def _const_int(self, node: ast.AST, env: dict[str, Value], what: str) -> int:
        val = self.expr(node, env)
        if not (val.type.dtype == "i64" and val.type.scalar()) or val.int_const is None:
            raise CompileError(f"{what} must be a compile-time integer dimension; got {val.type.describe()}")
        return int(val.int_const)

    def _call_args(self, call: ast.Call, env: dict[str, Value], builtin: str,
                   names: tuple[str, ...]) -> tuple[dict[str, Value], dict[str, ast.AST]]:
        if any(isinstance(a, ast.Starred) for a in call.args):
            raise CompileError("*args are not supported")
        if len(call.args) > len(names):
            raise CompileError(f"too many arguments to {builtin}")
        vals: dict[str, Value] = {}
        raws: dict[str, ast.AST] = {}
        for i, node in enumerate(call.args):
            vals[names[i]] = self.expr(node, env)
            raws[names[i]] = node
        for kw in call.keywords:
            if kw.arg is None:
                raise CompileError("**kwargs are not supported")
            if kw.arg not in names:
                raise CompileError(f"unknown argument {kw.arg!r} to {builtin}")
            if kw.arg in vals:
                raise CompileError(f"duplicate argument {kw.arg!r} to {builtin}")
            vals[kw.arg] = self.expr(kw.value, env)
            raws[kw.arg] = kw.value
        return vals, raws

    def _need(self, args: dict[str, Value], name: str, builtin: str) -> Value:
        if name not in args:
            raise CompileError(f"missing argument {name!r} in call to {builtin}")
        return args[name]

    def expr(self, node: ast.AST, env: dict[str, Value]) -> Value:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise CompileError("booleans are not supported in FFL v0.1")
            if isinstance(node.value, int):
                return Value(TensorType("i64", ()), int(node.value))
            if isinstance(node.value, float):
                return Value(TensorType("f32", ()), None)
            raise CompileError(f"unsupported literal: {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in self.shapes:
                return Value(TensorType("i64", ()), int(self.shapes[node.id]))
            if node.id in RUNTIME_BUILTINS:
                raise CompileError(f"builtin {node.id} used as a value")
            raise CompileError(f"unknown name: {node.id}")
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                v = self.expr(node.operand, env)
                if v.type.dtype == "f32" and v.type.scalar():
                    return Value(v.type, None)
                if v.type.dtype == "i64" and v.type.scalar():
                    return Value(v.type, None if v.int_const is None else -v.int_const)
                raise CompileError("unary minus only on scalars")
            raise CompileError("unsupported unary operator")
        if isinstance(node, ast.BinOp):
            a = self.expr(node.left, env)
            b = self.expr(node.right, env)
            opname = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}.get(type(node.op))
            if opname is None:
                raise CompileError("unsupported binary operator")
            if a.type.scalar() and b.type.scalar():
                if a.type.dtype == "i64" and b.type.dtype == "i64" and opname != "div":
                    av, bv = a.int_const, b.int_const
                    if av is not None and bv is not None:
                        cv = {"add": av + bv, "sub": av - bv, "mul": av * bv}[opname]
                    else:
                        cv = None
                    return Value(TensorType("i64", ()), cv)
                return Value(TensorType("f32", ()), None)
            if a.type.dtype != "f32" or b.type.dtype != "f32":
                raise CompileError("array arithmetic requires f32 arrays and matching shapes")
            if a.type.scalar():
                return Value(b.type, None)
            if b.type.scalar():
                return Value(a.type, None)
            if a.type.shape != b.type.shape:
                raise CompileError(f"elementwise {opname} shape mismatch: {a.type.describe()} vs {b.type.describe()}")
            self.ops.append({"op": f"elementwise_{opname}", "result_shape": list(a.type.shape),
                             "elements": _prod(a.type.shape)})
            return Value(a.type, None)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise CompileError("only named FFL builtins may be called in v0.1")
            name = node.func.id
            if name not in RUNTIME_BUILTINS:
                raise CompileError(f"unknown or unsupported function/builtin: {name}")
            return self._builtin(name, node, env)
        raise CompileError(f"unsupported expression node: {type(node).__name__}")

    def _builtin(self, name: str, call: ast.Call, env: dict[str, Value]) -> Value:
        if name == "phase_kernel":
            args, raws = self._call_args(call, env, name, ("seed", "B", "T", "D"))
            if len(args) != 4:
                raise CompileError("phase_kernel expects (seed, B, T, D)")
            seed = self._need(args, "seed", name)
            if not (seed.type.dtype == "i64" and seed.type.scalar()):
                raise CompileError("phase_kernel seed must be i64")
            dims = []
            for key in ("B", "T", "D"):
                if key not in raws:
                    raise CompileError(f"phase_kernel missing {key}")
                dims.append(self._const_int(raws[key], env, key))
            b, t, d = dims
            if min(b, t, d) <= 0:
                raise CompileError("phase_kernel dimensions must be positive")
            out = TensorType("f32", (t, t, d))
            self.ops.append({"op": "phase_kernel", "result_shape": list(out.shape),
                             "B": b, "T": t, "D": d, "synthesis_cosines": int(b * t * t * d)})
            return Value(out, None)
        if name == "field_recall":
            args, _ = self._call_args(call, env, name, ("W", "events", "query"))
            if len(args) != 3:
                raise CompileError("field_recall expects (W, events, query)")
            w = self._need(args, "W", name)
            ev = self._need(args, "events", name)
            qu = self._need(args, "query", name)
            if w.type.dtype != "f32" or len(w.type.shape) != 3:
                raise CompileError("field_recall W must be f32[T, T, D]")
            if ev.type.dtype != "f32" or len(ev.type.shape) != 3:
                raise CompileError("field_recall events must be f32[N, T, D]")
            if qu.type.dtype != "f32" or len(qu.type.shape) != 2:
                raise CompileError("field_recall query must be f32[N, T]")
            t, n, d = ev.type.shape[1], ev.type.shape[0], ev.type.shape[2]
            if w.type.shape != (t, t, d):
                raise CompileError(f"field_recall W shape mismatch: {w.type.describe()} vs expected f32[{t}, {t}, {d}]")
            if qu.type.shape != (n, t):
                raise CompileError(f"field_recall query shape mismatch: {qu.type.describe()} vs expected f32[{n}, {t}]")
            out = TensorType("f32", (n, d))
            self.ops.append({"op": "field_recall", "result_shape": list(out.shape),
                             "estimated_macs": int(n * t * d)})
            return Value(out, None)
        if name == "wta_logits":
            args, _ = self._call_args(call, env, name, ("scores", "codebook", "gain", "offset"))
            if "scores" not in args or "codebook" not in args:
                raise CompileError("wta_logits expects (scores, codebook[, gain, offset])")
            sc = args["scores"]
            cb = args["codebook"]
            if sc.type.dtype != "f32" or len(sc.type.shape) != 2:
                raise CompileError("wta_logits scores must be f32[N, C]")
            if cb.type.dtype != "f32" or len(cb.type.shape) != 2:
                raise CompileError("wta_logits codebook must be f32[C, D]")
            n, c = sc.type.shape
            if cb.type.shape[0] != c:
                raise CompileError(f"wta_logits codebook shape mismatch: {cb.type.describe()} vs scores {sc.type.describe()}")
            for opt in ("gain", "offset"):
                if opt in args and not (args[opt].type.scalar() and args[opt].type.dtype == "f32"):
                    raise CompileError(f"wta_logits {opt} must be a float scalar")
            out = TensorType("f32", (n, cb.type.shape[1]))
            self.ops.append({"op": "wta_logits", "result_shape": list(out.shape),
                             "comparisons": int(n * c)})
            return Value(out, None)
        if name == "matmul":
            args, _ = self._call_args(call, env, name, ("a", "b"))
            if len(args) != 2:
                raise CompileError("matmul expects (a, b)")
            a, b = args["a"], args["b"]
            if a.type.dtype != "f32" or b.type.dtype != "f32" or len(a.type.shape) != 2 or len(b.type.shape) != 2:
                raise CompileError("matmul expects two 2-D f32 tensors")
            m, k = a.type.shape
            k2, n = b.type.shape
            if k != k2:
                raise CompileError(f"matmul inner dimension mismatch: {a.type.describe()} @ {b.type.describe()}")
            out = TensorType("f32", (m, n))
            self.ops.append({"op": "matmul", "result_shape": list(out.shape), "estimated_macs": int(m * k * n)})
            return Value(out, None)
        if name == "transpose":
            args, _ = self._call_args(call, env, name, ("a",))
            if len(args) != 1:
                raise CompileError("transpose expects (a)")
            a = args["a"]
            if a.type.dtype != "f32" or len(a.type.shape) != 2:
                raise CompileError("transpose expects a 2-D f32 tensor")
            out = TensorType("f32", (a.type.shape[1], a.type.shape[0]))
            self.ops.append({"op": "transpose", "result_shape": list(out.shape)})
            return Value(out, None)
        if name in ("cos", "relu"):
            args, _ = self._call_args(call, env, name, ("x",))
            if len(args) != 1:
                raise CompileError(f"{name} expects (x)")
            x = args["x"]
            if x.type.dtype != "f32":
                raise CompileError(f"{name} expects f32")
            self.ops.append({"op": name, "result_shape": list(x.type.shape),
                             "elements": int(_prod(x.type.shape))})
            return Value(x.type, None)
        if name in ("mean", "sum", "argmax"):
            args, _ = self._call_args(call, env, name, ("x", "axis"))
            if "x" not in args or "axis" not in args:
                raise CompileError(f"{name} expects (x, axis=...)")
            x = args["x"]
            if x.type.dtype != "f32":
                raise CompileError(f"{name} expects f32 input")
            if not (args["axis"].type.scalar() and args["axis"].type.dtype == "i64" and args["axis"].int_const is not None):
                raise CompileError(f"{name} axis must be an integer constant")
            axis = int(args["axis"].int_const)
            if axis < 0:
                axis += len(x.type.shape)
            if not (0 <= axis < len(x.type.shape)):
                raise CompileError(f"{name} axis {axis} out of range for {x.type.describe()}")
            shape = tuple(s for i, s in enumerate(x.type.shape) if i != axis)
            dtype = "i64" if name == "argmax" else "f32"
            out = TensorType(dtype, shape)
            self.ops.append({"op": name, "result_shape": list(out.shape), "axis": axis,
                             "elements": int(_prod(x.type.shape))})
            return Value(out, None)
        raise CompileError(f"unknown builtin {name}")


class _StripAnnotations(ast.NodeTransformer):
    def visit_FunctionDef(self, node: ast.FunctionDef):
        node.returns = None
        for a in list(node.args.args) + list(node.args.kwonlyargs) + list(node.args.posonlyargs):
            a.annotation = None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        if node.value is None:
            return None
        return ast.Assign(targets=[node.target], value=self.visit(node.value))


def compile_source(source: str, filename: str = "<ffl>") -> CompilationResult:
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        raise CompileError(f"parse error: {exc}") from exc
    shapes: dict[str, int] = {}
    param_names: list[str] = []
    table_nodes: list[ast.AnnAssign] = []
    fn_nodes: dict[str, ast.FunctionDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target = stmt.targets[0].id
            if target == "shapes":
                if not isinstance(stmt.value, ast.Dict):
                    raise CompileError("shapes must be a dict literal of name: int")
                for k, v in zip(stmt.value.keys, stmt.value.values):
                    if not (isinstance(k, ast.Constant) and isinstance(k.value, str) and
                            isinstance(v, ast.Constant) and isinstance(v.value, int) and v.value > 0):
                        raise CompileError("shapes entries must be 'NAME': positive_int")
                    if k.value in shapes:
                        raise CompileError(f"duplicate shape {k.value}")
                    shapes[k.value] = int(v.value)
            elif target == "params":
                if not isinstance(stmt.value, (ast.List, ast.Tuple)) or not all(
                        isinstance(e, ast.Constant) and isinstance(e.value, str) for e in stmt.value.elts):
                    raise CompileError("params must be a list of table names")
                param_names = [e.value for e in stmt.value.elts]
            else:
                raise CompileError(f"unsupported top-level assignment to {target}")
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is None:
            if any(s.target.id == stmt.target.id for s in table_nodes):
                raise CompileError(f"duplicate table {stmt.target.id}")
            table_nodes.append(stmt)
        elif isinstance(stmt, ast.FunctionDef):
            if stmt.name in fn_nodes:
                raise CompileError(f"duplicate function {stmt.name}")
            if stmt.decorator_list:
                raise CompileError("decorators are not supported")
            if stmt.args.vararg or stmt.args.kwarg or stmt.args.kwonlyargs or stmt.args.posonlyargs:
                raise CompileError("only positional typed arguments are supported")
            fn_nodes[stmt.name] = stmt
        else:
            raise CompileError(f"unsupported top-level statement: {type(stmt).__name__}")
    if not shapes:
        raise CompileError("FFL module must declare shapes = {...}")

    tables: list[dict] = []
    for stmt in table_nodes:
        name = stmt.target.id
        t = _type_from_annotation(stmt.annotation, shapes)
        role = "param" if name in param_names else "model_table"
        tables.append({"name": name, "role": role, "dtype": t.dtype, "shape": list(t.shape),
                       "values": int(_prod(t.shape)), "bytes": int(_prod(t.shape)) * _DTYPE_BYTES.get(t.dtype, 0)})
    declared_names = {t["name"] for t in tables}
    for p in param_names:
        if p not in declared_names:
            raise CompileError(f"params entry {p!r} has no table declaration")

    sigs: dict[str, tuple[list[tuple[str, TensorType]], TensorType]] = {}
    for name, fn in fn_nodes.items():
        if fn.args.defaults or fn.args.kw_defaults:
            raise CompileError(f"default arguments are not supported ({name})")
        _check_supported_function_body(fn)
        args = []
        for a in fn.args.args:
            if a.annotation is None:
                raise CompileError(f"parameter {a.arg} in {name} needs a type annotation")
            args.append((a.arg, _type_from_annotation(a.annotation, shapes)))
        if fn.returns is None:
            raise CompileError(f"function {name} needs a return type annotation")
        sigs[name] = (args, _type_from_annotation(fn.returns, shapes))

    functions_manifest: dict[str, Any] = {}
    for name, fn in fn_nodes.items():
        args, ret = sigs[name]
        checker = _TypeChecker(shapes)
        env: dict[str, Value] = {argname: Value(t, None) for argname, t in args}
        for stmt in fn.body[:-1]:
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    raise CompileError("only simple name = expression assignments are supported")
                env[stmt.targets[0].id] = checker.expr(stmt.value, env)
            elif isinstance(stmt, ast.AnnAssign):
                if not isinstance(stmt.target, ast.Name) or stmt.value is None:
                    raise CompileError("invalid annotated assignment")
                val = checker.expr(stmt.value, env)
                declared = _type_from_annotation(stmt.annotation, shapes)
                if val.type != declared:
                    raise CompileError(f"annotation mismatch for {stmt.target.id}: {val.type.describe()} vs {declared.describe()}")
                env[stmt.target.id] = val
            else:
                raise CompileError("unsupported statement in function body")
        last = fn.body[-1]
        val = checker.expr(last.value, env)
        if val.type != ret:
            raise CompileError(f"return type mismatch in {name}: got {val.type.describe()}, expected {ret.describe()}")
        functions_manifest[name] = {
            "args": [{"name": a, **t.as_dict()} for a, t in args],
            "return": ret.as_dict(),
            "ops": checker.ops,
            "estimated_macs": int(sum(o.get("estimated_macs", 0) for o in checker.ops)),
        }

    stripped = deepcopy(tree)
    new_body: list[ast.stmt] = []
    for node in stripped.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "shapes":
            for k, v in shapes.items():
                new_body.append(ast.parse(f"{k} = {v}").body[0])
        elif isinstance(node, ast.AnnAssign) and node.value is None:
            continue
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "params":
            continue
        elif isinstance(node, ast.FunctionDef):
            new_body.append(_StripAnnotations().visit(node))
    stripped.body = new_body
    ast.fix_missing_locations(stripped)
    header = (
        f'"""Generated by FFL v{__version__} from {Path(filename).name}. Do not edit by hand."""\n'
        f"from fflang.runtime import {', '.join(RUNTIME_BUILTINS)}\n\n"
    )
    python_source = header + ast.unparse(stripped) + "\n"
    manifest = {
        "language": LANGUAGE, "version": __version__, "source": Path(filename).name,
        "shapes": shapes, "tables": tables,
        "parameters": int(sum(t["values"] for t in tables)),
        "model_bytes": int(sum(t["bytes"] for t in tables)),
        "functions": functions_manifest,
        "notes": "Static manifest from FFL v0.1 compiler. Bytes are dtype sizes for declared stored tables; MACs are static estimates for declared shapes.",
    }
    return CompilationResult(source_name=filename, python_source=python_source, manifest=manifest)


def compile_file(path: str | Path) -> CompilationResult:
    p = Path(path)
    return compile_source(p.read_text(encoding="utf-8"), filename=str(p))


def load_compiled(result: CompilationResult, module_name: str = "ffl_generated"):
    """Execute compiled source in a fresh module namespace and return the module."""
    mod = types.ModuleType(module_name)
    mod.__file__ = f"<{module_name}>"
    exec(compile(result.python_source, mod.__file__, "exec"), mod.__dict__)
    result.compiled = mod
    return mod
