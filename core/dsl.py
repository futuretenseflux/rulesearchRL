"""Parse learner programs and compile them to closures.

A program is restricted Python source. Agents write it, so it is never passed
to ``exec`` or ``eval``: it is parsed with ``ast``, checked against a
whitelist, and compiled into a tree of Python closures that call only the ops
in :mod:`ops`.

Shape of a program::

    N = 32                 # module-level numeric constants
    LR = 0.03

    STATE = {              # persistent tensors, shapes from constants,
        "W": (d_out, d_in),  # d_in, d_out and integer literals
    }

    def init(S):           # runs once per stream; state starts at zero
        S.W = normal(d_out, d_in) / sqrt(d_in)

    def step(S, x, f):     # x: input [d_in], f: feedback for the previous
        e = f - S.W @ x    #    output [d_out] (zeros on the first step)
        S.W += LR * outer(e, x)
        return S.W @ x     # prediction [d_out]

``d_in``, ``d_out`` and ``is_class`` (1.0 on classification streams, 0.0 on
regression streams) are readable as numbers anywhere in ``init`` and ``step``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from math import prod
from typing import Any, Callable

import numpy as np

from .ops import (
    BINOP_NAMES,
    CMPOP_NAMES,
    CONSTRUCTORS,
    MAX_NUMEL,
    OPS,
    ProgramError,
    pshape,
)

MAX_SOURCE_CHARS = 20_000
MAX_STATEMENTS = 200
MAX_NODES = 5_000
MAX_STATE_TENSORS = 32
DIM_NAMES = ("d_in", "d_out")  # usable as dimensions and as numbers
TASK_NAMES = DIM_NAMES + ("is_class",)  # is_class: 1.0 on class streams, 0.0 on reg


class Ctx:
    """Mutable run-time context shared by the compiled closures."""

    __slots__ = ("S", "L", "x", "f", "B", "rngs", "check", "cost", "dims", "shapes")

    def __init__(self, B: int, rngs, dims: dict[str, int], shapes: dict, check: bool):
        self.S: dict[str, Any] = {}
        self.L: dict[str, Any] = {}
        self.x = None
        self.f = None
        self.B = B
        self.rngs = rngs
        self.check = check
        self.cost = 0
        self.dims = dims  # d_in, d_out
        self.shapes = shapes  # state name -> per-stream shape


Expr = Callable[[Ctx], Any]
Stmt = Callable[[Ctx], None]


@dataclass
class Program:
    source: str
    consts: dict[str, float]
    state: dict[str, tuple]  # name -> tuple of dimension expressions
    init: list[Stmt]
    step: list[Stmt]
    ret: Expr
    ret_line: int
    uses_random_in_step: bool
    n_statements: int
    state_lines: dict[str, int] = field(default_factory=dict)

    def state_shapes(self, d_in: int, d_out: int) -> dict[str, tuple[int, ...]]:
        env = {**self.consts, "d_in": d_in, "d_out": d_out}
        shapes = {}
        for name, dims in self.state.items():
            shape = tuple(_eval_dim(d, env, name) for d in dims)
            if prod(shape) > MAX_NUMEL:
                raise ProgramError(
                    f"STATE[{name!r}]: shape {shape} has more than {MAX_NUMEL} elements"
                )
            shapes[name] = shape
        return shapes


def _eval_dim(d, env, name) -> int:
    if isinstance(d, int):
        v = d
    elif isinstance(d, str):
        v = env[d]
    else:  # ("*" | "+" | "//", a, b)
        a, b = _eval_dim(d[1], env, name), _eval_dim(d[2], env, name)
        v = {"*": a * b, "+": a + b, "//": a // b if b else 0}[d[0]]
    if float(v) != int(v) or int(v) < 1:
        raise ProgramError(f"STATE[{name!r}]: dimension {v} is not a positive integer")
    return int(v)


# --- parsing ---------------------------------------------------------------


def _err(node, msg) -> ProgramError:
    line = getattr(node, "lineno", None)
    return ProgramError(f"line {line}: {msg}" if line else msg)


def _number(node) -> float | None:
    """A numeric literal, possibly negated; None otherwise."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _number(node.operand)
        return None if v is None else (-v if isinstance(node.op, ast.USub) else v)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    return None


def parse(source: str) -> Program:
    if len(source) > MAX_SOURCE_CHARS:
        raise ProgramError(f"program is longer than {MAX_SOURCE_CHARS} characters")
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise ProgramError(f"line {e.lineno}: syntax error: {e.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ProgramError(f"program has more than {MAX_NODES} syntax nodes")

    consts: dict[str, float] = {}
    state_node = None
    funcs: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(
            node.value.value, str
        ):
            continue  # docstring
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(
            node.targets[0], ast.Name
        ):
            name = node.targets[0].id
            if name == "STATE":
                state_node = node.value
                continue
            _check_name(node, name)
            if name in TASK_NAMES or name in consts:
                raise _err(node, f"{name!r} is already defined")
            v = _number(node.value)
            if v is None:
                raise _err(node, f"module-level {name!r} must be a number literal")
            consts[name] = v
            continue
        if isinstance(node, ast.FunctionDef):
            if node.name not in ("init", "step") or node.name in funcs:
                raise _err(node, "only one `init` and one `step` function are allowed")
            funcs[node.name] = node
            continue
        raise _err(
            node,
            "only number constants, STATE, `def init(S)` and `def step(S, x, f)` "
            "are allowed at module level",
        )

    if state_node is None:
        raise ProgramError("missing STATE = {...}")
    for name in ("init", "step"):
        if name not in funcs:
            raise ProgramError(f"missing `def {name}`")

    state, state_lines = _parse_state(state_node, consts)
    c = _Compiler(consts, state)
    init = c.function(funcs["init"], ("S",))
    step = c.function(funcs["step"], ("S", "x", "f"))
    body, ret, ret_line = step
    if ret is None:
        raise _err(funcs["step"], "step must end with `return <prediction>`")
    if init[1] is not None:
        raise _err(funcs["init"], "init must not return a value")
    if c.n_statements > MAX_STATEMENTS:
        raise ProgramError(f"program has more than {MAX_STATEMENTS} statements")
    return Program(
        source=source,
        consts=consts,
        state=state,
        init=init[0],
        step=body,
        ret=ret,
        ret_line=ret_line,
        uses_random_in_step=c.random_in["step"],
        n_statements=c.n_statements,
        state_lines=state_lines,
    )


def _check_name(node, name):
    if name.startswith("_"):
        raise _err(node, f"names may not start with an underscore: {name!r}")
    if name in OPS:
        raise _err(node, f"{name!r} is the name of an op and cannot be reassigned")


def _parse_state(node, consts):
    if not isinstance(node, ast.Dict):
        raise _err(node, "STATE must be a dict literal")
    if len(node.keys) > MAX_STATE_TENSORS:
        raise _err(node, f"STATE may hold at most {MAX_STATE_TENSORS} tensors")
    state, lines = {}, {}
    for k, v in zip(node.keys, node.values):
        if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
            raise _err(node, "STATE keys must be string literals")
        name = k.value
        if not name.isidentifier() or name.startswith("_"):
            raise _err(k, f"bad state name {name!r}")
        if name in state:
            raise _err(k, f"state {name!r} declared twice")
        if not isinstance(v, ast.Tuple) or not 1 <= len(v.elts) <= 2:
            raise _err(v, f"STATE[{name!r}] must be a tuple of 1 or 2 dimensions")
        state[name] = tuple(_parse_dim(d, consts) for d in v.elts)
        lines[name] = k.lineno
    return state, lines


def _parse_dim(node, consts):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        if node.id in DIM_NAMES or node.id in consts:
            return node.id
        raise _err(node, f"unknown dimension {node.id!r}")
    if isinstance(node, ast.BinOp):
        sym = {ast.Mult: "*", ast.Add: "+", ast.FloorDiv: "//"}.get(type(node.op))
        if sym:
            return (sym, _parse_dim(node.left, consts), _parse_dim(node.right, consts))
    raise _err(node, "a dimension must be an integer, a constant, d_in or d_out")


# --- compiling -------------------------------------------------------------


class _Compiler:
    def __init__(self, consts, state):
        self.consts = consts
        self.state = state
        self.n_statements = 0
        self.random_in = {"init": False, "step": False}
        self.fn = ""

    def function(self, node: ast.FunctionDef, params: tuple[str, ...]):
        self.fn = node.name
        a = node.args
        names = tuple(p.arg for p in a.args)
        if (
            names != params
            or a.posonlyargs
            or a.kwonlyargs
            or a.vararg
            or a.kwarg
            or a.defaults
            or node.decorator_list
            or node.returns
        ):
            raise _err(node, f"must be declared exactly as `def {node.name}({', '.join(params)}):`")
        self.params = set(params) - {"S"}
        self.locals: set[str] = set()
        body: list[Stmt] = []
        ret, ret_line = None, 0
        stmts = node.body
        for i, s in enumerate(stmts):
            self.n_statements += 1
            if isinstance(s, ast.Return):
                if i != len(stmts) - 1:
                    raise _err(s, "return must be the last statement")
                if s.value is None:
                    raise _err(s, "return needs a value")
                ret, ret_line = self.expr(s.value), s.lineno
                continue
            st = self.stmt(s)
            if st is not None:
                body.append(st)
        return body, ret, ret_line

    def stmt(self, s) -> Stmt | None:
        if isinstance(s, ast.Pass):
            return None
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(
            s.value.value, str
        ):
            return None
        if isinstance(s, ast.Assign):
            if len(s.targets) != 1:
                raise _err(s, "assign to one target at a time")
            value = self.expr(s.value)
            return self.assign(s.targets[0], value, s)
        if isinstance(s, ast.AugAssign):
            opname = BINOP_NAMES.get(type(s.op).__name__)
            if opname is None:
                raise _err(s, "only +=, -=, *= and /= are allowed")
            current = self.expr(_as_load(s.target))
            value = self._call(OPS[opname], [current, self.expr(s.value)], s)
            return self.assign(s.target, value, s)
        raise _err(s, f"{type(s).__name__} statements are not allowed (no loops, ifs or calls)")

    def assign(self, target, value: Expr, node) -> Stmt:
        line = node.lineno
        if isinstance(target, ast.Name):
            name = target.id
            _check_name(target, name)
            if name in self.params or name == "S" or name in self.consts or name in TASK_NAMES:
                raise _err(target, f"cannot assign to {name!r}")
            self.locals.add(name)

            def st(ctx, name=name):
                ctx.L[name] = value(ctx)

            return _wrap(st, line)
        if _is_state_attr(target):
            name = target.attr
            if name not in self.state:
                raise _err(target, f"S.{name} is not declared in STATE")

            def st(ctx, name=name):
                v = value(ctx)
                want = ctx.shapes[name]
                got = pshape(v)
                if got != want:
                    if ctx.check:
                        try:
                            np.broadcast_shapes(got or (), want)
                        except ValueError:
                            raise ProgramError(
                                f"S.{name} has shape {want}, cannot assign shape {got or ()}"
                            ) from None
                        if got is not None and len(got) > len(want):
                            raise ProgramError(
                                f"S.{name} has shape {want}, cannot assign shape {got}"
                            )
                    v = np.broadcast_to(_lift_to(v, len(want)), (ctx.B,) + want).copy()
                ctx.S[name] = v

            return _wrap(st, line)
        raise _err(target, "can only assign to a local name or to S.<state>")

    def expr(self, n) -> Expr:
        v = _number(n)
        if v is not None:
            c = float(v)
            return lambda ctx: c
        if isinstance(n, ast.Name):
            name = n.id
            if name in self.locals:
                return lambda ctx: ctx.L[name]
            if name in self.params:
                return (lambda ctx: ctx.x) if name == "x" else (lambda ctx: ctx.f)
            if name in self.consts:
                c = float(self.consts[name])
                return lambda ctx: c
            if name in TASK_NAMES:
                return lambda ctx: float(ctx.dims[name])
            if name in OPS:
                raise _err(n, f"{name!r} is an op; call it as {name}(...)")
            raise _err(n, f"unknown name {name!r}")
        if _is_state_attr(n):
            name = n.attr
            if name not in self.state:
                raise _err(n, f"S.{name} is not declared in STATE")
            return lambda ctx: ctx.S[name]
        if isinstance(n, ast.BinOp):
            left, right = self.expr(n.left), self.expr(n.right)
            t = type(n.op).__name__
            if t in BINOP_NAMES:
                return self._call(OPS[BINOP_NAMES[t]], [left, right], n)
            if t == "MatMult":
                return self._matmult(left, right, n)
            if t == "Pow":
                if _number(n.right) == 2:
                    return self._call(OPS["square"], [left], n)
                raise _err(n, "only `** 2` is allowed; use sqrt, exp or log")
            raise _err(n, f"operator {t} is not allowed")
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.USub):
                return self._call(OPS["neg"], [self.expr(n.operand)], n)
            if isinstance(n.op, ast.UAdd):
                return self.expr(n.operand)
            raise _err(n, "only unary minus is allowed")
        if isinstance(n, ast.Compare):
            if len(n.ops) != 1:
                raise _err(n, "chained comparisons are not allowed")
            t = type(n.ops[0]).__name__
            if t not in CMPOP_NAMES:
                raise _err(n, "only >, <, >= and <= are allowed")
            return self._call(
                OPS[CMPOP_NAMES[t]], [self.expr(n.left), self.expr(n.comparators[0])], n
            )
        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in OPS:
                what = ast.unparse(n.func)
                raise _err(n, f"unknown function {what!r}")
            if n.keywords:
                raise _err(n, "keyword arguments are not allowed")
            if any(isinstance(a, ast.Starred) for a in n.args):
                raise _err(n, "*args is not allowed")
            op = OPS[n.func.id]
            if op.arity is not None and len(n.args) != op.arity:
                raise _err(n, f"{op.name} takes {op.arity} argument(s), got {len(n.args)}")
            if op.name in ("normal", "uniform"):
                self.random_in[self.fn] = True
            return self._call(op, [self.expr(a) for a in n.args], n)
        raise _err(n, f"{type(n).__name__} expressions are not allowed")

    def _call(self, op, args: list[Expr], node) -> Expr:
        fn, line = op.fn, node.lineno
        is_ctor = op.name in CONSTRUCTORS

        if len(args) == 1:
            (a0,) = args

            def run(ctx):
                v0 = a0(ctx)
                if ctx.check:
                    return _checked(ctx, op, [v0], is_ctor, line)
                return fn(ctx, v0)

        elif len(args) == 2:
            a0, a1 = args

            def run(ctx):
                v0, v1 = a0(ctx), a1(ctx)
                if ctx.check:
                    return _checked(ctx, op, [v0, v1], is_ctor, line)
                return fn(ctx, v0, v1)

        else:

            def run(ctx):
                vals = [a(ctx) for a in args]
                if ctx.check:
                    return _checked(ctx, op, vals, is_ctor, line)
                return fn(ctx, *vals)

        return run

    def _matmult(self, left, right, node) -> Expr:
        line = node.lineno
        table = {(2, 1): OPS["matvec"], (1, 2): OPS["vecmat"], (2, 2): OPS["matmul"],
                 (1, 1): OPS["dot"]}

        def run(ctx):
            a, b = left(ctx), right(ctx)
            ra, rb = np.ndim(a) - 1, np.ndim(b) - 1
            op = table.get((ra, rb))
            if ctx.check:
                if op is None:
                    raise ProgramError(
                        f"line {line}: @ needs vectors or matrices, got shapes "
                        f"{pshape(a)} and {pshape(b)}"
                    )
                return _checked(ctx, op, [a, b], False, line)
            return op.fn(ctx, a, b)

        return run


def _checked(ctx, op, vals, is_ctor, line):
    try:
        shapes = [pshape(v) for v in vals]
        if not is_ctor:
            out = op.shape(*shapes)
            if out is not None and prod(out) > MAX_NUMEL:
                raise ProgramError(f"{op.name}: result {out} has more than {MAX_NUMEL} elements")
        res = op.fn(ctx, *vals)
        ctx.cost += op.cost(pshape(res), *shapes)
        return res
    except ProgramError as e:
        msg = str(e)
        raise ProgramError(msg if msg.startswith("line ") else f"line {line}: {msg}") from None


def _wrap(st: Stmt, line: int) -> Stmt:
    def run(ctx):
        if not ctx.check:
            return st(ctx)
        try:
            return st(ctx)
        except ProgramError as e:
            msg = str(e)
            raise ProgramError(msg if msg.startswith("line ") else f"line {line}: {msg}") from None
        except (ValueError, TypeError, IndexError, FloatingPointError) as e:
            raise ProgramError(f"line {line}: {e}") from None

    return run


def _lift_to(v, rank):
    if np.ndim(v) == 0:
        return v
    r = v.ndim - 1
    return v.reshape(v.shape[:1] + (1,) * (rank - r) + v.shape[1:]) if r < rank else v


def _is_state_attr(n) -> bool:
    return (
        isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name)
        and n.value.id == "S"
        and not n.attr.startswith("_")
    )


def _as_load(target):
    if isinstance(target, ast.Name):
        return ast.copy_location(ast.Name(id=target.id, ctx=ast.Load()), target)
    if isinstance(target, ast.Attribute):
        return ast.copy_location(
            ast.Attribute(value=target.value, attr=target.attr, ctx=ast.Load()), target
        )
    raise _err(target, "can only assign to a local name or to S.<state>")
