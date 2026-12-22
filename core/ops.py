"""Operations a learner program may call.

Values at run time are one of two kinds:

* a constant: a Python or NumPy scalar with ``ndim == 0``, shared by all streams;
* a batched tensor: an array whose axis 0 runs over streams. Its *per-stream*
  shape is ``arr.shape[1:]``, so a per-stream scalar has shape ``(B,)``.

Every op is written against per-stream semantics and implemented on the batch.
Elementwise ops follow NumPy broadcasting on per-stream shapes.

Each op has a shape rule, used during the dry run to reject bad programs
before any large array is allocated, and a cost in multiply-adds per stream,
used for the compute cap.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Callable

import numpy as np

# Largest number of elements any single per-stream tensor may have.
MAX_NUMEL = 1 << 16
EPS = 1e-8


class ProgramError(Exception):
    """An error in the program, reported back to its author."""


Shape = tuple[int, ...]


def pshape(v) -> Shape | None:
    """Per-stream shape, or None for a constant."""
    if np.ndim(v) == 0:
        return None
    return tuple(np.shape(v)[1:])


def _numel(s: Shape | None) -> int:
    return 1 if not s else prod(s)


def _lift(a, rank: int):
    """Insert singleton axes after the batch axis so ``a`` has per-stream rank ``rank``."""
    r = np.ndim(a) - 1
    if r < 0 or r >= rank:
        return a
    return a.reshape(a.shape[:1] + (1,) * (rank - r) + a.shape[1:])


def _align(*vals):
    rank = max(np.ndim(v) - 1 for v in vals)
    return [_lift(v, rank) for v in vals]


# --- shape rules -----------------------------------------------------------


def _broadcast(name: str, *shapes: Shape | None) -> Shape | None:
    real = [s for s in shapes if s is not None]
    if not real:
        return None
    try:
        return tuple(np.broadcast_shapes(*real))
    except ValueError:
        raise ProgramError(
            f"{name}: shapes {', '.join(str(s) for s in real)} cannot be broadcast together"
        ) from None


def _need(name: str, s: Shape | None, rank: int, what: str) -> Shape:
    if s is None or len(s) != rank:
        kind = {0: "a scalar", 1: "a vector", 2: "a matrix"}[rank]
        got = "a constant" if s is None else f"shape {s}"
        raise ProgramError(f"{name}: {what} must be {kind}, got {got}")
    return s


# --- op table --------------------------------------------------------------


@dataclass(frozen=True)
class Op:
    name: str
    arity: int | None  # None: variadic (constructors take dimensions)
    fn: Callable  # (ctx, *args) -> value
    shape: Callable  # (*per-stream shapes) -> per-stream shape (None = constant)
    cost: Callable  # (out_shape, *in_shapes) -> int
    group: str
    doc: str


OPS: dict[str, Op] = {}


def _reg(name, arity, group, doc, shape, cost):
    def deco(fn):
        OPS[name] = Op(name, arity, fn, shape, cost, group, doc)
        return fn

    return deco


def _cost_out(out, *ins):
    return _numel(out)


def _cost_max(out, *ins):
    return max([_numel(out)] + [_numel(s) for s in ins])


# Elementwise unary ----------------------------------------------------------

_UNARY = {
    "relu": (lambda a: np.maximum(a, 0.0), "max(a, 0)"),
    "tanh": (np.tanh, "hyperbolic tangent"),
    "sigmoid": (lambda a: 1.0 / (1.0 + np.exp(-a)), "1 / (1 + exp(-a))"),
    "exp": (np.exp, "e^a"),
    "log": (np.log, "natural log (NaN or -inf for a <= 0)"),
    "abs": (np.abs, "|a|"),
    "sqrt": (np.sqrt, "square root (NaN for a < 0)"),
    "sign": (np.sign, "-1, 0 or 1"),
    "square": (np.square, "a * a"),
    "neg": (np.negative, "-a"),
}

for _name, (_f, _doc) in _UNARY.items():

    def _make(f):
        return lambda ctx, a: f(a)

    _reg(_name, 1, "elementwise", _doc, lambda a, n=_name: _broadcast(n, a), _cost_out)(
        _make(_f)
    )

# Elementwise binary ---------------------------------------------------------

_BINARY = {
    "add": (np.add, "a + b"),
    "sub": (np.subtract, "a - b"),
    "mul": (np.multiply, "a * b"),
    "div": (np.divide, "a / b"),
    "minimum": (np.minimum, "elementwise min"),
    "maximum": (np.maximum, "elementwise max"),
    "gt": (lambda a, b: np.greater(a, b).astype(np.float64), "1.0 where a > b else 0.0"),
    "lt": (lambda a, b: np.less(a, b).astype(np.float64), "1.0 where a < b else 0.0"),
    "ge": (lambda a, b: np.greater_equal(a, b).astype(np.float64), "1.0 where a >= b"),
    "le": (lambda a, b: np.less_equal(a, b).astype(np.float64), "1.0 where a <= b"),
}

for _name, (_f, _doc) in _BINARY.items():

    def _make2(f):
        def fn(ctx, a, b):
            a, b = _align(a, b)
            return f(a, b)

        return fn

    _reg(
        _name, 2, "elementwise", _doc, lambda a, b, n=_name: _broadcast(n, a, b), _cost_out
    )(_make2(_f))


@_reg(
    "where",
    3,
    "elementwise",
    "b where c != 0 else d",
    lambda c, a, b: _broadcast("where", c, a, b),
    _cost_out,
)
def _where(ctx, c, a, b):
    c, a, b = _align(c, a, b)
    return np.where(c != 0, a, b)


@_reg(
    "clip",
    3,
    "elementwise",
    "a limited to [lo, hi]",
    lambda a, lo, hi: _broadcast("clip", a, lo, hi),
    _cost_out,
)
def _clip(ctx, a, lo, hi):
    a, lo, hi = _align(a, lo, hi)
    return np.minimum(np.maximum(a, lo), hi)


# Linear algebra -------------------------------------------------------------


def _s_matvec(m, v):
    a, b = _need("matvec", m, 2, "first argument")
    (c,) = _need("matvec", v, 1, "second argument")
    if b != c:
        raise ProgramError(f"matvec: matrix {m} and vector {v} do not match")
    return (a,)


@_reg("matvec", 2, "linear", "M @ v: [a,b] x [b] -> [a]", _s_matvec,
      lambda out, m, v: _numel(m))
def _matvec(ctx, m, v):
    return np.einsum("zij,zj->zi", m, v)


def _s_vecmat(v, m):
    (c,) = _need("vecmat", v, 1, "first argument")
    a, b = _need("vecmat", m, 2, "second argument")
    if a != c:
        raise ProgramError(f"vecmat: vector {v} and matrix {m} do not match")
    return (b,)


@_reg("vecmat", 2, "linear", "v @ M: [a] x [a,b] -> [b]", _s_vecmat,
      lambda out, v, m: _numel(m))
def _vecmat(ctx, v, m):
    return np.einsum("zi,zij->zj", v, m)


def _s_matmul(p, q):
    a, b = _need("matmul", p, 2, "first argument")
    c, d = _need("matmul", q, 2, "second argument")
    if b != c:
        raise ProgramError(f"matmul: shapes {p} and {q} do not match")
    return (a, d)


@_reg("matmul", 2, "linear", "A @ B: [a,b] x [b,c] -> [a,c]", _s_matmul,
      lambda out, p, q: p[0] * p[1] * q[1])
def _matmul(ctx, p, q):
    return np.matmul(p, q)


def _s_outer(u, v):
    (a,) = _need("outer", u, 1, "first argument")
    (b,) = _need("outer", v, 1, "second argument")
    return (a, b)


@_reg("outer", 2, "linear", "u v^T: [a] x [b] -> [a,b]", _s_outer, _cost_out)
def _outer(ctx, u, v):
    return u[:, :, None] * v[:, None, :]


def _s_transpose(m):
    a, b = _need("transpose", m, 2, "argument")
    return (b, a)


@_reg("transpose", 1, "linear", "[a,b] -> [b,a]", _s_transpose, _cost_out)
def _transpose(ctx, m):
    return np.swapaxes(m, 1, 2)


def _s_dot(u, v):
    (a,) = _need("dot", u, 1, "first argument")
    (b,) = _need("dot", v, 1, "second argument")
    if a != b:
        raise ProgramError(f"dot: vectors {u} and {v} differ in length")
    return ()


@_reg("dot", 2, "linear", "u . v: [a] x [a] -> scalar", _s_dot, lambda out, u, v: u[0])
def _dot(ctx, u, v):
    return np.einsum("zi,zi->z", u, v)


# Reductions and vector ops --------------------------------------------------


def _s_reduce(name):
    def rule(a):
        if a is None:
            raise ProgramError(f"{name}: argument must be a tensor, got a constant")
        return ()

    return rule


def _flat(a):
    return a.reshape(a.shape[0], -1)


for _name, _f, _doc in [
    ("sum", lambda a: _flat(a).sum(1), "sum of all elements -> scalar"),
    ("mean", lambda a: _flat(a).mean(1), "mean of all elements -> scalar"),
    ("max", lambda a: _flat(a).max(1), "largest element -> scalar"),
    ("min", lambda a: _flat(a).min(1), "smallest element -> scalar"),
    ("norm", lambda a: np.sqrt(np.square(_flat(a)).sum(1)), "L2 norm of all elements -> scalar"),
]:

    def _make3(f):
        return lambda ctx, a: f(a)

    _reg(_name, 1, "reduce", _doc, _s_reduce(_name), lambda out, a: _numel(a))(_make3(_f))


def _s_vec(name):
    def rule(a):
        return _need(name, a, 1, "argument")

    return rule


@_reg("softmax", 1, "vector", "softmax over a vector", _s_vec("softmax"),
      lambda out, a: 3 * _numel(a))
def _softmax(ctx, a):
    z = a - a.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@_reg("onehot_argmax", 1, "vector", "one-hot vector marking the largest element",
      _s_vec("onehot_argmax"), _cost_out)
def _onehot_argmax(ctx, a):
    out = np.zeros_like(a)
    out[np.arange(a.shape[0]), np.argmax(a, axis=1)] = 1.0
    return out


def _s_tensor(name):
    def rule(a):
        if a is None:
            raise ProgramError(f"{name}: argument must be a tensor, got a constant")
        return a

    return rule


@_reg("normalize", 1, "vector", "a / (norm(a) + 1e-8), for a vector or matrix",
      _s_tensor("normalize"), lambda out, a: 2 * _numel(a))
def _normalize(ctx, a):
    n = np.sqrt(np.square(_flat(a)).sum(1))
    return a / (n.reshape((-1,) + (1,) * (a.ndim - 1)) + EPS)


# Memory ---------------------------------------------------------------------


def _s_push(m, v):
    k, w = _need("push", m, 2, "first argument")
    (c,) = _need("push", v, 1, "second argument")
    if c != w:
        raise ProgramError(f"push: row length {w} of {m} does not match vector {v}")
    return (k, w)


@_reg("push", 2, "memory",
      "FIFO buffer: shift the rows of M down by one and put v in row 0",
      _s_push, _cost_out)
def _push(ctx, m, v):
    return np.concatenate([v[:, None, :], m[:, :-1, :]], axis=1)


def _s_attend(keys, vals, q):
    k, n = _need("attend", keys, 2, "keys")
    k2, m = _need("attend", vals, 2, "values")
    (n2,) = _need("attend", q, 1, "query")
    if k != k2:
        raise ProgramError(f"attend: keys {keys} and values {vals} have different row counts")
    if n != n2:
        raise ProgramError(f"attend: keys {keys} and query {q} do not match")
    return (m,)


@_reg("attend", 3, "memory",
      "read by content: softmax(K @ q) @ V, with K [k,n], V [k,m], q [n] -> [m]",
      _s_attend, lambda out, keys, vals, q: _numel(keys) + _numel(vals) + 3 * keys[0])
def _attend(ctx, keys, vals, q):
    s = np.einsum("zkn,zn->zk", keys, q)
    s = s - s.max(axis=1, keepdims=True)
    w = np.exp(s)
    w = w / w.sum(axis=1, keepdims=True)
    return np.einsum("zk,zkm->zm", w, vals)


# Constructors ---------------------------------------------------------------


def _dims(name, args) -> Shape:
    if not 1 <= len(args) <= 2:
        raise ProgramError(f"{name}: takes 1 or 2 dimensions, got {len(args)}")
    out = []
    for a in args:
        if np.ndim(a) != 0:
            raise ProgramError(f"{name}: dimensions must be constants, not tensors")
        if float(a) != int(a) or int(a) < 1:
            raise ProgramError(f"{name}: dimension {a} is not a positive integer")
        out.append(int(a))
    if prod(out) > MAX_NUMEL:
        raise ProgramError(f"{name}: {tuple(out)} has more than {MAX_NUMEL} elements")
    return tuple(out)


def _ctor(name, doc, make):
    OPS[name] = Op(
        name,
        None,
        lambda ctx, *dims: make(ctx, (ctx.B,) + _dims(name, dims)),
        None,  # shape comes from the values of the arguments; see dims_op
        _cost_out,
        "constructor",
        doc,
    )


_ctor("zeros", "zeros(a) or zeros(a, b): all zeros", lambda ctx, s: np.zeros(s))
_ctor("ones", "ones(a) or ones(a, b): all ones", lambda ctx, s: np.ones(s))
_ctor(
    "normal",
    "normal(a) or normal(a, b): independent N(0, 1) samples",
    lambda ctx, s: np.stack([g.standard_normal(s[1:]) for g in ctx.rngs]),
)
_ctor(
    "uniform",
    "uniform(a) or uniform(a, b): independent samples from U(-1, 1)",
    lambda ctx, s: np.stack([g.uniform(-1.0, 1.0, s[1:]) for g in ctx.rngs]),
)
def _eye(ctx, s):
    if len(s) != 2:
        raise ProgramError("eye: takes exactly 1 dimension")
    if s[1] * s[1] > MAX_NUMEL:
        raise ProgramError(f"eye: {s[1]} x {s[1]} has more than {MAX_NUMEL} elements")
    return np.broadcast_to(np.eye(s[1]), (s[0], s[1], s[1])).copy()


_ctor("eye", "eye(a): the a x a identity matrix", _eye)

CONSTRUCTORS = frozenset(n for n, op in OPS.items() if op.group == "constructor")
RANDOM_OPS = frozenset({"normal", "uniform"})

# Python operators map onto these ops.
BINOP_NAMES = {"Add": "add", "Sub": "sub", "Mult": "mul", "Div": "div"}
CMPOP_NAMES = {"Gt": "gt", "Lt": "lt", "GtE": "ge", "LtE": "le"}


def reference() -> str:
    """Markdown table of every op, for the DSL reference shown to agents."""
    order = ["elementwise", "linear", "reduce", "vector", "memory", "constructor"]
    lines = []
    for g in order:
        lines.append(f"**{g}**")
        lines.append("")
        for op in OPS.values():
            if op.group == g:
                args = "dims" if op.arity is None else ", ".join("abc"[: op.arity])
                lines.append(f"- `{op.name}({args})`: {op.doc}")
        lines.append("")
    return "\n".join(lines)
