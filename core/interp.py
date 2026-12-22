"""Run compiled programs over batches of streams.

``dry_run`` runs one stream with every shape checked and every op costed, so a
bad program fails fast with a line number and before any large array exists.
``run`` then executes a whole batch without checks. Programs are straight-line
code, so shapes and per-step cost are the same at every step and one checked
step is enough.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import numpy as np

from .dsl import Ctx, Program
from .ops import ProgramError, pshape


@dataclass(frozen=True)
class Footprint:
    """Resources a program uses at one (d_in, d_out)."""

    state_floats: int
    step_cost: int


def _task(d_in, d_out, is_class) -> dict:
    return {"d_in": d_in, "d_out": d_out, "is_class": 1.0 if is_class else 0.0}


def _init(prog: Program, ctx: Ctx, shapes):
    ctx.S = {name: np.zeros((ctx.B,) + shape) for name, shape in shapes.items()}
    ctx.L = {}
    for st in prog.init:
        st(ctx)


def _step(prog: Program, ctx: Ctx, x, f, d_out):
    ctx.L = {}
    ctx.x, ctx.f = x, f
    for st in prog.step:
        st(ctx)
    y = prog.ret(ctx)
    if ctx.check:
        got = pshape(y)
        if got != (d_out,):
            raise ProgramError(
                f"line {prog.ret_line}: step must return a vector of shape ({d_out},) "
                f"[d_out], got {'a constant' if got is None else got}"
            )
    return y


def dry_run(prog: Program, d_in: int, d_out: int, seed: int = 0,
            is_class: bool = False) -> Footprint:
    """Check shapes for one (d_in, d_out) and measure the per-step cost."""
    shapes = prog.state_shapes(d_in, d_out)
    rng = np.random.default_rng(seed)
    ctx = Ctx(1, [rng], _task(d_in, d_out, is_class), shapes, check=True)
    with np.errstate(all="ignore"):
        _init(prog, ctx, shapes)
        x = rng.standard_normal((1, d_in))
        _step(prog, ctx, x, np.zeros((1, d_out)), d_out)
        ctx.cost = 0
        f = np.eye(d_out)[[0]]
        _step(prog, ctx, rng.standard_normal((1, d_in)), f, d_out)
    return Footprint(
        state_floats=sum(prod(s) for s in shapes.values()), step_cost=ctx.cost
    )


@dataclass
class RunResult:
    Y: np.ndarray  # [B, T, d_out] predictions
    finite: np.ndarray  # [B] True if every prediction was finite
    state: dict[str, np.ndarray]  # final state, [B, ...] per tensor


def run(prog: Program, X: np.ndarray, F: np.ndarray, seeds,
        is_class: bool = False) -> RunResult:
    """Run ``prog`` on a batch of streams.

    X: [B, T, d_in] inputs. F: [B, T, d_out] feedback targets. At step t the
    program sees X[:, t] and F[:, t - 1] (zeros at t = 0), and its output is
    scored against F[:, t]. The program never sees F[:, t] before predicting.
    ``is_class`` is visible to the program as the constant ``is_class``.
    """
    B, T, d_in = X.shape
    d_out = F.shape[2]
    shapes = prog.state_shapes(d_in, d_out)
    rngs = [np.random.default_rng(int(s)) for s in seeds]
    ctx = Ctx(B, rngs, _task(d_in, d_out, is_class), shapes, check=False)
    Y = np.empty((B, T, d_out))
    zero = np.zeros((B, d_out))
    with np.errstate(all="ignore"):
        _init(prog, ctx, shapes)
        for t in range(T):
            y = _step(prog, ctx, X[:, t], F[:, t - 1] if t else zero, d_out)
            Y[:, t] = y
    finite = np.isfinite(Y).all(axis=(1, 2))
    return RunResult(Y=Y, finite=finite, state=ctx.S)
